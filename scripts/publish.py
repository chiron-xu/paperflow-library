"""Promote the latest main checkout and replace the catalog after verification."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

import httpx

from scripts.common import (
    PUBLIC_BUCKET,
    STAGING_BUCKET,
    Catalog,
    CatalogContributor,
    CatalogPaper,
    Manifest,
    ManifestFile,
    PaperCard,
    WireError,
    identity_matches,
    load_manifests,
    wire_json,
)
from scripts.github import GitHub, Superseded, collision_comment, merged_gate
from scripts.pr_gate import REPO_ROOT, checkout_sha
from scripts.s3_client import S3Client, S3Error

EDITION_CACHE = "public, max-age=31536000, immutable"
CATALOG_CACHE = "public, max-age=300, stale-while-revalidate=600"
CATALOG_KEY = "published/catalog.json"


def catalog_paper(manifest: Manifest, arxiv_version: int | str | None = None) -> CatalogPaper:
    data = manifest.model_dump(include=set(PaperCard.model_fields))
    if data["arxiv_version"] is None:
        data["arxiv_version"] = f"v{arxiv_version}" if isinstance(arxiv_version, int) else arxiv_version
    paths = {file.path for file in manifest.files}
    return CatalogPaper(
        **data, slug=manifest.slug, revision=manifest.revision, published_prefix=manifest.prefix,
        contributor=CatalogContributor(github_login=manifest.contributor.github_login),
        has_origin_pdf="origin.pdf" in paths, has_dual_pdf="dual.pdf" in paths,
    )


def cache_matches(value: str, expected: str) -> bool:
    return {item.strip().lower() for item in value.split(",")} == set(expected.split(", "))


def check_published(headers: httpx.Headers, file: ManifestFile, *, preseeded: bool = False) -> None:
    if headers.get("content-length") != str(file.size):
        raise S3Error("Published file size disagrees with its manifest")
    checksum = headers.get("x-amz-meta-sha256")
    if (not preseeded or checksum is not None) and checksum != file.sha256:
        raise S3Error("Published file checksum metadata disagrees with its manifest")
    if headers.get("content-type", "").split(";")[0] != file.mime or not cache_matches(headers.get("cache-control", ""), EDITION_CACHE):
        raise S3Error("Published file is missing its media type or immutable cache metadata")


def promote(storage: S3Client, manifest: Manifest, staging: str, public: str) -> int:
    # Copy bundle.json last so older workers can use it as a completion hint.
    files = sorted(manifest.files, key=lambda file: file.path == "bundle.json")
    copied = 0
    for file in files:
        destination = f"published/{manifest.prefix}/{file.path}"
        existing = storage.head_object(public, destination)
        if existing is not None:
            check_published(existing, file, preseeded=manifest.staging_id is None)
            continue
        if manifest.staging_id is None:
            raise S3Error("A prepublished seed object is missing")
        source = f"staging/{manifest.staging_id}/{file.path}"
        etag = storage.verified_etag(staging, source, size=file.size, sha256=file.sha256)
        storage.copy_object(staging, source, public, destination, content_type=file.mime,
                            cache_control=EDITION_CACHE, sha256=file.sha256, source_etag=etag)
        headers = storage.head_object(public, destination)
        if headers is None:
            raise S3Error("Copied object is missing")
        check_published(headers, file)
        copied += 1
    return copied


def publish(
    storage: S3Client, manifests: list[Manifest], *,
    staging: str = STAGING_BUCKET, public: str = PUBLIC_BUCKET,
    gate_for: Callable[[Manifest], dict], assert_main: Callable[[], None],
) -> tuple[Catalog, int]:
    # Check provenance before any externally visible writes.
    gates = {paper.slug: gate_for(paper) for paper in manifests if paper.staging_id}
    catalog = Catalog(papers=[catalog_paper(paper, gates.get(paper.slug, {}).get("arxiv_version"))
                              for paper in sorted(manifests, key=lambda item: item.slug)])
    copied = sum(promote(storage, paper, staging, public) for paper in manifests)
    assert_main()
    catalog_bytes = wire_json(catalog.model_dump())
    previous = storage.get_object(public, CATALOG_KEY, allow_missing=True)
    if (previous.status_code == 404 or previous.content != catalog_bytes
            or not cache_matches(previous.headers.get("cache-control", ""), CATALOG_CACHE)):
        storage.put_object(public, CATALOG_KEY, catalog_bytes, content_type="application/json",
                           cache_control=CATALOG_CACHE)

    # If a run stops mid-copy or mid-cleanup, a rerun finishes the remaining work.
    for paper in manifests:
        if not paper.staging_id:
            continue
        for file in paper.files:
            key = f"staging/{paper.staging_id}/{file.path}"
            if storage.head_object(staging, key) is not None:
                storage.delete_object(staging, key)
        index = f"preview-index/pr-{gates[paper.slug]['pr']}.json"
        if storage.head_object(staging, index) is not None:
            storage.delete_object(staging, index)
    return catalog, copied


def _set_output(name: str, value: str) -> None:
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as file:
            file.write(f"{name}={value}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    try:
        manifests = load_manifests(args.repo_root)
        with httpx.Client(timeout=httpx.Timeout(120, connect=10), trust_env=False) as http:
            github = GitHub.from_env(http)
            storage = S3Client.from_env(http, "PUBLISH_S3")
            head = checkout_sha(args.repo_root)

            @cache
            def head_papers_tree() -> str | None:
                return github.papers_tree_sha(head)

            def assert_main() -> None:
                current = github.main_head()
                if current != head and github.papers_tree_sha(current) != head_papers_tree():
                    raise Superseded("Main papers/ advanced; deferring to newer queued publish run")

            @cache
            def get_gate(slug: str) -> dict:
                return merged_gate(github, args.repo_root, by_slug[slug])

            by_slug = {paper.slug: paper for paper in manifests}
            assert_main()
            catalog, count = publish(
                storage, manifests, staging=os.getenv("STAGING_BUCKET", STAGING_BUCKET),
                public=os.getenv("PUBLIC_BUCKET", PUBLIC_BUCKET),
                gate_for=lambda paper: get_gate(paper.slug), assert_main=assert_main,
            )
            if manifests:
                for pull, submitted in github.open_submissions():
                    for paper in manifests:
                        if identity_matches(paper, submitted):
                            gate = get_gate(paper.slug) if paper.staging_id else {}
                            if number := gate.get("pr"):
                                collision_comment(github, pull.number, number,
                                                  "A revision for this paper was published from")
                            break
            _set_output("published", "true")
            print(f"Published catalog with {len(catalog.papers)} papers and {count} newly copied objects")
            return 0
    except Superseded as exc:
        if os.getenv("GITHUB_ACTIONS") == "true":
            _set_output("published", "false")
            print(f"Publish deferred: {exc}")
            return 0
        print(f"Publish failed: {exc}", file=sys.stderr)
        return 1
    except (WireError, OSError) as exc:
        print(f"Publish failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
