"""Promote the latest main checkout and replace the catalog after verification."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
import sys
import threading
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import TypeVar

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
CATALOG_CACHE = "public, max-age=60, stale-while-revalidate=120"
CATALOG_KEY = "published/catalog.json"
DEFAULT_S3_WORKERS = 16
DEFAULT_GITHUB_WORKERS = 8

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class _PendingCopy:
    manifest: Manifest
    file: ManifestFile
    source: str
    destination: str
    etag: str


def _run_concurrent(
    items: Sequence[T],
    fn: Callable[[T], R],
    *,
    max_workers: int,
) -> list[R]:
    if not items:
        return []
    workers = max(1, min(max_workers, len(items)))
    if workers == 1:
        return [fn(item) for item in items]

    abort = threading.Event()

    def guarded(item: T) -> R | None:
        if abort.is_set():
            return None
        try:
            return fn(item)
        except BaseException:
            abort.set()
            raise

    results: list[R | None] = [None] * len(items)
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(guarded, item): idx for idx, item in enumerate(items)}
        for future in as_completed(futures):
            idx = futures[future]
            try:
                results[idx] = future.result()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                    abort.set()
                    for pending in futures:
                        pending.cancel()
    if first_error is not None:
        raise first_error
    return results  # type: ignore[return-value]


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


def _promote_many(
    storage: S3Client,
    manifests: Sequence[Manifest],
    staging: str,
    public: str,
    *,
    max_workers: int = DEFAULT_S3_WORKERS,
) -> int:
    entries = [(manifest, file) for manifest in manifests for file in manifest.files]

    def verify_one(entry: tuple[Manifest, ManifestFile]) -> _PendingCopy | None:
        manifest, file = entry
        destination = f"published/{manifest.prefix}/{file.path}"
        existing = storage.head_object(public, destination)
        if existing is not None:
            check_published(existing, file, preseeded=manifest.staging_id is None)
            return None
        if manifest.staging_id is None:
            raise S3Error("A prepublished seed object is missing")
        source = f"staging/{manifest.staging_id}/{file.path}"
        etag = storage.verified_etag(staging, source, size=file.size, sha256=file.sha256)
        return _PendingCopy(
            manifest=manifest,
            file=file,
            source=source,
            destination=destination,
            etag=etag,
        )

    def copy_one(item: _PendingCopy) -> None:
        storage.copy_object(
            staging, item.source, public, item.destination,
            content_type=item.file.mime, cache_control=EDITION_CACHE,
            sha256=item.file.sha256, source_etag=item.etag,
        )
        headers = storage.head_object(public, item.destination)
        if headers is None:
            raise S3Error("Copied object is missing")
        check_published(headers, item.file)

    # Phase 1: check all existing published objects and verify every staging source before writing.
    pending = [item for item in _run_concurrent(entries, verify_one, max_workers=max_workers) if item is not None]
    if not pending:
        return 0

    # Phase 2: copy assets concurrently, then copy bundle.json last as a completion marker.
    non_bundles = [item for item in pending if item.file.path != "bundle.json"]
    bundles = [item for item in pending if item.file.path == "bundle.json"]
    _run_concurrent(non_bundles, copy_one, max_workers=max_workers)
    _run_concurrent(bundles, copy_one, max_workers=max_workers)
    return len(pending)


def promote(
    storage: S3Client,
    manifest: Manifest,
    staging: str,
    public: str,
    *,
    max_workers: int = DEFAULT_S3_WORKERS,
) -> int:
    return _promote_many(storage, [manifest], staging, public, max_workers=max_workers)


def publish(
    storage: S3Client, manifests: list[Manifest], *,
    staging: str = STAGING_BUCKET, public: str = PUBLIC_BUCKET,
    gate_for: Callable[[Manifest], dict], assert_main: Callable[[], None],
    max_workers: int = DEFAULT_S3_WORKERS,
) -> tuple[Catalog, int]:
    # Check provenance before any externally visible writes.
    staged = [paper for paper in manifests if paper.staging_id]
    gate_results = _run_concurrent(staged, gate_for, max_workers=min(DEFAULT_GITHUB_WORKERS, max_workers))
    gates = {paper.slug: gate for paper, gate in zip(staged, gate_results, strict=True)}
    catalog = Catalog(papers=[catalog_paper(paper, gates.get(paper.slug, {}).get("arxiv_version"))
                              for paper in sorted(manifests, key=lambda item: item.slug)])
    copied = _promote_many(storage, manifests, staging, public, max_workers=max_workers)
    assert_main()
    catalog_bytes = wire_json(catalog.model_dump())
    previous = storage.get_object(public, CATALOG_KEY, allow_missing=True)
    if (previous.status_code == 404 or previous.content != catalog_bytes
            or not cache_matches(previous.headers.get("cache-control", ""), CATALOG_CACHE)):
        storage.put_object(public, CATALOG_KEY, catalog_bytes, content_type="application/json",
                           cache_control=CATALOG_CACHE)

    # If a run stops mid-copy or mid-cleanup, a rerun finishes the remaining work.
    cleanup_keys = list(dict.fromkeys([
        *(f"staging/{paper.staging_id}/{file.path}" for paper in staged for file in paper.files),
        *(f"preview-index/pr-{gates[paper.slug]['pr']}.json" for paper in staged),
    ]))

    def delete_if_present(key: str) -> None:
        if storage.head_object(staging, key) is not None:
            storage.delete_object(staging, key)

    _run_concurrent(cleanup_keys, delete_if_present, max_workers=max_workers)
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
        limits = httpx.Limits(
            max_connections=max(32, DEFAULT_S3_WORKERS * 2),
            max_keepalive_connections=max(20, DEFAULT_S3_WORKERS + 4),
        )
        with httpx.Client(timeout=httpx.Timeout(120, connect=10), limits=limits, trust_env=False) as http:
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
