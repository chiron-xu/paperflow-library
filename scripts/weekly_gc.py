"""Delete inactive public revisions once all their objects have aged seven days."""

from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import os
import re
import sys
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from scripts.common import PUBLIC_BUCKET, WireError, load_manifests
from scripts.github import GitHub
from scripts.pr_gate import REPO_ROOT, checkout_sha
from scripts.s3_client import ObjectInfo, S3Client

GRACE = timedelta(days=7)
EDITION_KEY = re.compile(r"published/((?:arxiv_[a-z0-9._-]+|doi_[a-f0-9]{16}))/([a-f0-9]{12})/.+")


def collect(
    storage: S3Client, bucket: str, active: set[tuple[str, str]], *, dry_run: bool = False,
    now: datetime | None = None, assert_main: Callable[[], None],
) -> list[str]:
    cutoff = (now or datetime.now(UTC)) - GRACE
    inactive: dict[tuple[str, str], list[ObjectInfo]] = defaultdict(list)
    for entry in storage.list_objects_v2(bucket, prefix="published/"):
        match = EDITION_KEY.fullmatch(entry.key)
        if match and ".." not in match[1] and match.groups() not in active:
            inactive[match.groups()].append(entry)
    eligible = sorted(entry.key for group in inactive.values()
                      if all(entry.last_modified < cutoff for entry in group) for entry in group)
    if not dry_run and eligible:
        assert_main()
        for key in eligible:
            storage.delete_object(bucket, key)
    return eligible


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        active = {(paper.slug, paper.revision) for paper in load_manifests(args.repo_root)}
        with httpx.Client(timeout=60, trust_env=False) as http:
            head = checkout_sha(args.repo_root)

            def assert_main() -> None:
                if GitHub.from_env(http).main_head() != head:
                    raise WireError("Main advanced; retry garbage collection from latest main")

            keys = collect(
                S3Client.from_env(http, "GC_S3"), os.getenv("PUBLIC_BUCKET", PUBLIC_BUCKET),
                active, dry_run=args.dry_run, assert_main=assert_main,
            )
        for key in keys:
            print(f"{'Would delete' if args.dry_run else 'Deleted'} {key}")
        print(f"{len(keys)} eligible objects")
        return 0
    except (WireError, OSError) as exc:
        print(f"GC failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
