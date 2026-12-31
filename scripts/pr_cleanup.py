"""Delete preview state and discard staging for a closed or definitively failed PR."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
import sys

import httpx

from scripts.common import STAGING_BUCKET, WireError, load_manifests, required_env
from scripts.github import (
    GitHub,
    GitHubError,
    Superseded,
    gate_evidence,
    trusted_submitter,
)
from scripts.pr_gate import REPO_ROOT, verify_submission_binding
from scripts.s3_client import S3Client


def cleanup(github: GitHub, storage: S3Client, number: int, head: str, *, failed: bool, bucket: str) -> int:
    pull = github.pull(number)
    states = {"open", "closed"} if failed else {"closed"}
    if pull.head != head or pull.state not in states or (failed and pull.merged):
        return 0
    gate = gate_evidence(github, pull, conclusion="failure") if failed else None
    if failed and gate is None:
        return 0
    preview = f"preview-index/pr-{number}.json"
    storage.delete_object(bucket, preview)
    if pull.merged or not trusted_submitter(pull, github.repo, required_env("SUBMISSION_APP_LOGIN")):
        return 0
    try:
        manifest = github.submission(pull, require_regular=True).manifest
        verify_submission_binding(pull, manifest)
    except GitHubError:
        raise
    except WireError:
        # Gateway lifecycle expiration handles ambiguous or malformed submissions.
        return 0
    if failed and gate is not None and gate[1].get("staging_id") != manifest.staging_id:
        return 0
    if any(candidate.staging_id == manifest.staging_id for candidate in load_manifests(REPO_ROOT)):
        return 0
    if any(candidate.staging_id == manifest.staging_id
           for _, candidate in github.open_submissions(exclude=number)):
        return 0
    prefix = f"staging/{manifest.staging_id}/"
    objects = list(storage.list_objects_v2(bucket, prefix=prefix))
    current = github.pull(number)
    if (
        (current.head, current.merged) != (pull.head, pull.merged)
        or (current.state != pull.state and not (failed and current.state == "closed"))
    ):
        raise Superseded("PR changed while preparing cleanup")
    if gate is not None and gate_evidence(github, current, conclusion="failure") != gate:
        return 0
    for entry in objects:
        storage.delete_object(bucket, entry.key)
    return len(objects)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args()
    try:
        with httpx.Client(timeout=30, trust_env=False) as http:
            deleted = cleanup(
                GitHub.from_env(http), S3Client.from_env(http, "CLEANUP_S3"),
                int(required_env("PR_NUMBER")), required_env("PR_HEAD_SHA"), failed=args.failed,
                bucket=os.getenv("STAGING_BUCKET", STAGING_BUCKET),
            )
        print(f"Removed preview and {deleted} staged objects when applicable")
        return 0
    except Superseded:
        return 0
    except (WireError, OSError) as exc:
        print(f"Cleanup failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
