"""Layer 1. Run as python -m scripts.pr_gate, or python scripts/pr_gate.py."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlencode, urlsplit

import httpx

from scripts.academic import AcademicUnavailable, verify_identity
from scripts.bundle import Bundle, audit_bundle, audit_privacy, audit_svg, strings
from scripts.common import (
    MAX_MANIFEST_BYTES,
    STAGING_BUCKET,
    ConfigurationError,
    Manifest,
    ManifestFile,
    PreviewIndex,
    WireError,
    identity_matches,
    load_manifests,
    parse_json,
    read_limited,
    required_env,
    revision_for,
    sign_preview_token,
    version_number,
    wire_json,
)
from scripts.github import (
    GATE_LABELS,
    GATE_MARKER,
    REVIEW_LABELS,
    GitHub,
    GitHubError,
    Pull,
    Superseded,
    collision_comment,
    merged_gate,
    trusted_submitter,
)
from scripts.retry import HTTP_BACKOFF, retry_after_seconds, wait_before_retry
from scripts.s3_client import S3Client, S3Error

RANGE_SIZE = 4096
PREVIEW_TTL = 72 * 60 * 60
REPO_ROOT = Path(__file__).resolve().parents[1]


class StagingUnavailable(WireError):
    pass


class DuplicateSubmission(WireError):
    """The paper is already published and no upgrade was verified."""


class BundleReader(Protocol):
    def read(self, file: ManifestFile, full: bool) -> bytes: ...


class LocalBundle:
    def __init__(self, root: Path) -> None:
        if root.is_symlink() or not root.is_dir():
            raise WireError("Bundle directory must be a real directory")
        self.root = root

    def read(self, file: ManifestFile, full: bool) -> bytes:
        path = self.root / file.path
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise WireError("Missing or non-regular bundle file")
        if path.stat().st_size != file.size:
            raise WireError("Local file size disagrees with the manifest")
        if full:
            return read_limited(path, file.size)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            prefix = stream.read(RANGE_SIZE)
            digest.update(prefix)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != file.sha256:
            raise WireError("Local binary SHA-256 disagrees with the manifest")
        return prefix


def service_origin(name: str) -> str:
    raw = required_env(name).rstrip("/")
    try:
        url = urlsplit(raw)
        if url.scheme == "https" and url.hostname and not (url.username or url.path or url.query or url.fragment):
            return raw
    except ValueError:
        pass
    raise ConfigurationError(f"{name} must be an HTTPS origin")


class StagingBundle:
    def __init__(self, http: httpx.Client, origin: str, secret: str, staging_id: str) -> None:
        self.http = http
        self.url = f"{origin}/internal/staging/staging/{quote(staging_id, safe='/')}/"
        self.secret = secret

    @classmethod
    def from_env(cls, http: httpx.Client, manifest: Manifest) -> StagingBundle:
        if manifest.staging_id is None:
            raise WireError("CI submission requires a staging ID")
        return cls(http, service_origin("WORKER_ORIGIN"), required_env("WORKER_INTERNAL_SECRET"), manifest.staging_id)

    def read(self, file: ManifestFile, full: bool) -> bytes:
        headers = {"X-Internal-Secret": self.secret, "Accept-Encoding": "identity"}
        length = file.size if full else min(file.size, RANGE_SIZE)
        if not full:
            headers["Range"] = f"bytes=0-{RANGE_SIZE - 1}"
        url = self.url + quote(file.path, safe="/")
        for delay in (*HTTP_BACKOFF, None):
            retry_after = 0
            try:
                with self.http.stream("GET", url, headers=headers, follow_redirects=False) as response:
                    status = response.status_code
                    if status == 429 or status >= 500:
                        retry_after = retry_after_seconds(response.headers.get("retry-after"))
                    else:
                        return self._read_response(response, file, full, length)
                message = f"Worker staging read returned HTTP {status}"
            except httpx.RequestError:
                message = "Worker staging read failed"
            if delay is None or not wait_before_retry(delay, retry_after):
                raise StagingUnavailable(message) from None

    @staticmethod
    def _read_response(response: httpx.Response, file: ManifestFile, full: bool, length: int) -> bytes:
        status = response.status_code
        if status == 404:
            raise WireError("Listed staging object was not found")
        if status in {401, 403}:
            raise StagingUnavailable(f"Worker staging read returned HTTP {status}")
        if status != (200 if full else 206):
            raise WireError("Worker did not return the requested full object or byte range")
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise StagingUnavailable("Worker returned an encoded staging response")
        if not full and response.headers.get("content-range") != f"bytes 0-{length - 1}/{file.size}":
            raise WireError("Staging Content-Range disagrees with the manifest")
        raw = bytearray()
        for chunk in response.iter_bytes():
            if len(raw) + len(chunk) > length:
                raise WireError("Staging response exceeds the declared size")
            raw.extend(chunk)
        if len(raw) != length:
            raise WireError("Staging response has the wrong byte length")
        return bytes(raw)


def full_file(reader: BundleReader, file: ManifestFile) -> bytes:
    data = reader.read(file, True)
    if len(data) != file.size or hashlib.sha256(data).hexdigest() != file.sha256:
        raise WireError("Full staging file size or SHA-256 disagrees with the manifest")
    return data


def verify_magic(path: str, prefix: bytes) -> None:
    suffix = Path(path).suffix
    checks = {
        ".pdf": prefix.startswith(b"%PDF-"),
        ".webp": prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP",
        ".png": prefix.startswith(b"\x89PNG\r\n\x1a\n"),
        ".jpg": prefix.startswith(b"\xff\xd8\xff"),
        ".jpeg": prefix.startswith(b"\xff\xd8\xff"),
    }
    if not checks.get(suffix):
        raise WireError(f"Invalid {suffix} file signature")


def load_bundle(reader: BundleReader, manifest: Manifest) -> Bundle:
    file = next(file for file in manifest.files if file.path == "bundle.json")
    payload = parse_json(full_file(reader, file))
    if not isinstance(payload, dict):
        raise WireError("Bundle must be a JSON object")
    bundle = Bundle.validate_wire(payload)
    for value in strings(payload):
        audit_privacy(value)
    revision = payload.pop("revision")
    if revision != manifest.revision or revision_for(manifest.files, payload) != revision:
        raise WireError("Revision disagrees with the bundle and file list")
    return bundle


def audit_files(reader: BundleReader, manifest: Manifest) -> Bundle:
    bundle = load_bundle(reader, manifest)
    assets = {file.path for file in manifest.files if file.path.startswith("assets/")}
    for file in manifest.files:
        if file.path.endswith(".svg"):
            audit_svg(full_file(reader, file), assets)
        elif file.path != "bundle.json":
            verify_magic(file.path, reader.read(file, False))
    return bundle


@dataclass(frozen=True)
class Dedup:
    same_version: bool
    note: str


def compare_main(candidate: Manifest, existing: list[Manifest], version: int | None) -> Dedup:
    matches = [paper for paper in existing if identity_matches(candidate, paper)]
    if not matches:
        return Dedup(False, "New academic record")
    if len(matches) != 1 or matches[0].slug != candidate.slug:
        raise WireError("Academic identity collides with a different paper on main")
    old = matches[0]
    if any(a and b and a.lower() != b.lower() for a, b in
           ((old.arxiv_id, candidate.arxiv_id), (old.doi, candidate.doi))):
        raise WireError("Existing paper has a conflicting academic identifier")
    if ((old.arxiv_id and not candidate.arxiv_id) or (old.doi and not candidate.doi)):
        raise WireError("A revision must preserve existing academic identifiers")
    old_version = version_number(old.arxiv_version)
    if old_version is not None:
        if version is None:
            raise WireError("Cannot compare an unresolved arXiv version with main")
        if version < old_version:
            raise DuplicateSubmission(
                f"arXiv version downgrade from v{old_version} to v{version}. "
                "A newer version is already published in the library"
            )
        if version > old_version:
            return Dedup(False, f"arXiv upgrade v{old_version} → v{version}")
        raise DuplicateSubmission(f"arXiv v{version} is already published in the library")
    raise DuplicateSubmission(
        "This paper is already published in the library. A revision requires a verified arXiv version increase"
    )


def audit(http: httpx.Client, manifest: Manifest, reader: BundleReader, main: list[Manifest],
          *, skip_network: bool = False) -> dict:
    for value in strings(manifest.model_dump(exclude_none=True)):
        audit_privacy(value)
    bundle = audit_files(reader, manifest)
    total, translated = audit_bundle(bundle, manifest)
    version = (version_number(manifest.arxiv_version) or version_number(bundle.arxiv_version)
               or version_number(bundle.paper.arxiv_version))
    identity = None if skip_network else verify_identity(http, manifest, version)
    dedup = compare_main(manifest, main, version if identity is None else identity.arxiv_version)
    return {
        "title_similarity": None if identity is None else identity.title_similarity,
        "author_similarity": None if identity is None else identity.author_similarity,
        "arxiv_version": version if identity is None else identity.arxiv_version,
        "same_version": dedup.same_version,
        "dedup_note": dedup.note,
        "zero_scripts": True,
        "translatable_blocks": total,
        "translated_blocks": translated,
        "files_checked": len(manifest.files),
    }


def comment_body(result: dict, url: str | None = None) -> str:
    marker = f"<!-- {GATE_MARKER} {wire_json(result).decode()} -->"
    status = result["status"]
    title = {"passed": "Passed", "failed": "Failed", "retry": "Retry required"}[status]
    lines = [marker, "", f"### PaperFlow Layer 1 · {title}", "", "| Check | Result |", "| --- | --- |"]
    if status != "passed":
        lines.append(f"| Gate | {result['reason']} |")
    else:
        lines += [
            "| PR diff, submitter, staging owner and revision | Passed |",
            f"| Main deduplication | {result['dedup_note']} |",
            f"| Academic title / authors | {result['title_similarity']:.3f} / {result['author_similarity']:.3f} |",
            f"| File integrity, size and signatures | {result['files_checked']} files checked |",
            "| Schema, credentials, image origins and script audit | Passed |",
            f"| Translation coverage | {result['translated_blocks']}/{result['translatable_blocks']} |",
        ]
        collisions = ", ".join(f"#{other}" for other in result["collisions"]) or "None"
        lines.append(f"| Open PR collisions | {collisions} |")
        lines += ["", f"[Open live preview (72 hours)]({url})"]
    return "\n".join(lines)


def checkout_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    except subprocess.CalledProcessError:
        raise GitHubError("Cannot resolve the trusted main checkout") from None


def output_status(status: str) -> None:
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as file:
            file.write(f"gate={status}\n")


def verify_submission_binding(pull: Pull, manifest: Manifest) -> None:
    if manifest.staging_id is None:
        raise WireError("Submission requires a staging ID")
    expected = f"submit/{manifest.slug}-{manifest.revision}"
    if pull.head_ref not in {expected, f"{expected}-{manifest.staging_id[-12:]}"}:
        raise WireError("PR branch does not match the submission revision")
    login = manifest.contributor.github_login
    declaration = (
        "submitted anonymously through paperflow."
        if login is None else f"submitted by @{login.casefold()} through paperflow."
    )
    if pull.body.strip().casefold() != declaration:
        raise WireError("GitHub App declaration does not match the contributor")


def run_ci(http: httpx.Client, repo_root: Path) -> int:
    github = GitHub.from_env(http)
    number = int(required_env("PR_NUMBER"))
    pull = github.pull(number)
    expected = {
        "PR_HEAD_SHA": pull.head, "PR_HEAD_REF": pull.head_ref, "PR_HEAD_REPO": pull.head_repo,
        "PR_BASE_REF": pull.base, "PR_AUTHOR": pull.author,
    }
    if (pull.state != "open" or pull.base != "main"
            or any(os.environ.get(name, value) != value for name, value in expected.items())):
        print("Gate skipped because the PR changed")
        return 0
    check = github.start_gate(pull)
    result = {"pr": number, "head_sha": pull.head, "status": "failed"}
    auto_close = False
    storage = None
    preview_key = f"preview-index/pr-{number}.json"
    try:
        github.replace_labels(pull, GATE_LABELS + REVIEW_LABELS)
        storage = S3Client.from_env(http, "PREVIEW_S3")
        bucket = os.getenv("STAGING_BUCKET", STAGING_BUCKET)
        storage.delete_object(bucket, preview_key)
        if not trusted_submitter(pull, github.repo, required_env("SUBMISSION_APP_LOGIN")):
            raise WireError("PR must be opened by the configured submission GitHub App")
        manifest = github.submission(pull, require_regular=True).manifest
        verify_submission_binding(pull, manifest)
        result["staging_id"] = manifest.staging_id
        main_sha = checkout_sha(repo_root)
        if not github.main_advance_is_disjoint(main_sha, github.main_head(), manifest):
            raise GitHubError("Main advanced since checkout; rerun against current main")
        main = load_manifests(repo_root)
        for existing in main:
            if (identity_matches(existing, manifest) and existing.arxiv_id
                    and existing.arxiv_version is None and existing.staging_id):
                existing.arxiv_version = merged_gate(github, repo_root, existing)["arxiv_version"]
        try:
            result.update(audit(http, manifest, StagingBundle.from_env(http, manifest), main))
        except DuplicateSubmission:
            if not github.main_advance_is_disjoint(main_sha, github.main_head(), manifest):
                raise GitHubError("Main advanced during the gate; rerun against current main") from None
            raise
        result["collisions"] = github.collisions(pull, manifest)
        for other in result["collisions"]:
            collision_comment(github, other, number, "An open submission also matches this academic record in")
        github.assert_open_head(pull)
        if not github.main_advance_is_disjoint(main_sha, github.main_head(), manifest):
            raise GitHubError("Main advanced during the gate; rerun against current main")
        token = sign_preview_token(number, int(time.time()) + PREVIEW_TTL, required_env("PREVIEW_HMAC_SECRET"))
        url = service_origin("PUBLIC_SITE_ORIGIN") + "/?" + urlencode({"preview_pr": number, "preview_token": token})
        index = PreviewIndex.for_manifest(manifest, pull.head)
        storage.put_object(bucket, preview_key, wire_json(index.model_dump()), content_type="application/json",
                           cache_control="private, no-store")
        result.update(status="passed", main_sha=main_sha, revision=manifest.revision)
        github.assert_open_head(pull)
        github.comment(number, f"<!-- {GATE_MARKER} ", comment_body(result, url))
        github.replace_labels(pull, GATE_LABELS, ("gate:passed",))
        github.assert_open_head(pull)
        github.finish_gate(check, "success", "Layer 1 passed", result)
        output_status("passed")
        return 0
    except Superseded:
        if storage is not None:
            storage.delete_object(bucket, preview_key)
        github.finish_gate(check, "cancelled", "PR changed", dict(result, status="superseded"))
        return 0
    except (AcademicUnavailable, StagingUnavailable, GitHubError, S3Error, ConfigurationError) as exc:
        result.update(status="retry", reason=str(exc))
        conclusion, label = "action_required", ()
    except WireError as exc:
        auto_close = isinstance(exc, DuplicateSubmission)
        reason = f"{exc}. This PR will be closed automatically." if auto_close else str(exc)
        result.update(status="failed", reason=reason)
        conclusion, label = "failure", ("gate:failed",)

    github.finish_gate(check, conclusion, "Layer 1 " + result["status"], result)
    if auto_close:
        # A close can succeed even if the response is lost. Keep failed cleanup eligible.
        output_status("failed")
    try:
        github.assert_open_head(pull)
        if not auto_close:
            output_status(result["status"])
        github.comment(number, f"<!-- {GATE_MARKER} ", comment_body(result))
        github.replace_labels(pull, GATE_LABELS, label)
        if auto_close:
            current = github.assert_open_head(pull)
            if "gate:failed" not in current.labels or "gate:passed" in current.labels:
                raise Superseded("PR gate labels changed before the duplicate close")
            if not github.close_pull(current):
                print(f"GitHub declined to close duplicate PR #{number}", file=sys.stderr)
    except Superseded:
        if not auto_close:
            return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["ci", "local"])
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args()
    with httpx.Client(timeout=30, trust_env=False) as http:
        try:
            if args.mode == "ci":
                if args.skip_network or args.manifest or args.bundle_dir:
                    parser.error("offline arguments are only valid with --mode local")
                return run_ci(http, args.repo_root)
            if not (args.manifest and args.bundle_dir):
                parser.error("local mode requires --manifest and --bundle-dir")
            if args.manifest.is_symlink() or args.manifest.parent.is_symlink() or not args.manifest.is_file():
                raise WireError("Local manifest must be a regular file")
            manifest = Manifest.read(read_limited(args.manifest, MAX_MANIFEST_BYTES))
            if args.manifest.name != "manifest.json" or args.manifest.parent.name != manifest.slug:
                raise WireError("Local manifest must be at <slug>/manifest.json")
            result = audit(http, manifest, LocalBundle(args.bundle_dir), load_manifests(args.repo_root),
                           skip_network=args.skip_network)
            print(wire_json(dict(result, status="passed")).decode())
            return 0
        except (AcademicUnavailable, StagingUnavailable, GitHubError, S3Error, ConfigurationError) as exc:
            print(f"Retry required: {exc}", file=sys.stderr)
            return 2
        except (WireError, OSError, ValueError) as exc:
            message = str(exc) if isinstance(exc, WireError) else "Invalid input or unavailable local file"
            print(f"Gate failed: {message}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
