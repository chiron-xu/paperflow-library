"""Narrow GitHub REST client for trusted-branch Actions and Devbox reviewers."""

from __future__ import annotations

import base64
import binascii
import os
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from time import time
from typing import Any
from urllib.parse import quote

import httpx

from scripts.common import (
    MANIFEST_PATH,
    MAX_MANIFEST_BYTES,
    Manifest,
    WireError,
    identity_matches,
    parse_json,
    required_env,
    wire_json,
)
from scripts.retry import HTTP_BACKOFF, MAX_DELAY, TRANSIENT_HTTP, retry_after_seconds, wait_before_retry

GATE_LABELS = ("gate:passed", "gate:failed")
REVIEW_LABELS = ("ai-review:pass", "ai-review:needs-human", "ai-review:reject", "ai-review:done")
REVIEW_MARKER = "<!-- paperflow-ai-review-v1 "
REVIEW_SCORE_FIELDS = ("translation_accuracy", "terminology_consistency", "insight_fidelity")
GATE_MARKER = "paperflow-gate-v1"
GATE_CHECK = "gate"
ACTION_APP = "github-actions"
SHA = re.compile(r"[0-9a-f]{40}")
REPO = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
OPEN_PULLS_QUERY = {"state": "open", "base": "main"}
PAGE_SIZE = 100
COMPARE_COMMIT_LIMIT = 60
COMPARE_FILE_LIMIT = 300


class GitHubError(WireError):
    pass


class GitHubUnavailable(GitHubError):
    def __init__(self, message: str, retry_after: float) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class GitHubRateLimited(GitHubError):
    """GitHub API primary rate limit is exhausted beyond the retry window."""


class Superseded(WireError):
    """A completed operation belongs to an older PR head."""


@dataclass(frozen=True)
class Pull:
    number: int
    head: str
    base: str
    head_repo: str
    head_ref: str
    author: str
    author_type: str
    body: str
    state: str
    merged: bool
    labels: frozenset[str]


@dataclass(frozen=True)
class Submission:
    path: str
    manifest: Manifest


def as_pull(data: dict[str, Any]) -> Pull:
    head = data["head"]
    if not SHA.fullmatch(head["sha"]):
        raise GitHubError("GitHub returned an invalid commit SHA")
    return Pull(
        number=data["number"], head=head["sha"], base=data["base"]["ref"],
        head_repo=(head["repo"] or {}).get("full_name", ""), head_ref=head["ref"],
        author=data["user"]["login"], author_type=data["user"]["type"], body=data.get("body") or "", state=data["state"],
        merged=data.get("merged", False), labels=frozenset(label["name"] for label in data["labels"]),
    )


def trusted_submitter(pull: Pull, repo: str, app_login: str) -> bool:
    return (
        pull.base == "main" and pull.head_repo.lower() == repo.lower()
        and pull.author_type == "Bot" and pull.author.lower() == app_login.lower()
    )


def _rate_limit_reset(headers: httpx.Headers) -> float | None:
    if headers.get("x-ratelimit-remaining") == "0":
        try:
            reset_in = int(headers.get("x-ratelimit-reset", "")) - time()
        except (ValueError, OverflowError):
            return None
        if -MAX_DELAY <= reset_in <= MAX_DELAY:
            return max(0.0, reset_in)
    return None


class GitHub:
    def __init__(self, http: httpx.Client, repo: str, token: str) -> None:
        if not REPO.fullmatch(repo):
            raise GitHubError("Invalid GitHub repository name")
        self.http, self.repo = http, repo
        self.url = f"https://api.github.com/repos/{repo}"
        self.headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._commit_trees: dict[str, str] = {}
        self._trees: dict[str, dict[str, tuple[str, str]]] = {}
        self._manifests: dict[tuple[str, str], Manifest] = {}
        self._compares: dict[tuple[str, str], tuple[list[str], dict[str, str]]] = {}

    @staticmethod
    def _cache_put(cache: dict, key: Any, value: Any, *, limit: int = 2048) -> None:
        if len(cache) >= limit:
            cache.clear()
        cache[key] = value

    @classmethod
    def from_env(cls, http: httpx.Client, repo: str | None = None) -> GitHub:
        return cls(http, repo or required_env("GITHUB_REPOSITORY"), required_env("GITHUB_TOKEN"))

    def request(
        self, method: str, route: str, *, expected: tuple[int, ...] = (200,),
        headers: dict[str, str] | None = None, backoff: tuple[int, ...] = HTTP_BACKOFF, **kwargs,
    ) -> httpx.Response:
        method = method.upper()
        idempotent = method in {"GET", "HEAD", "PUT", "DELETE", "PATCH"}
        if idempotent:
            retry_statuses = TRANSIENT_HTTP
        else:
            retry_statuses = frozenset({429, 503}) if method == "POST" else frozenset()
        for delay in (*backoff, None):
            retry_after = 0
            try:
                response = self.http.request(
                    method, self.url + route, headers=self.headers | (headers or {}), follow_redirects=False, **kwargs,
                )
            except httpx.RequestError:
                if not idempotent:
                    raise GitHubError("GitHub API is unavailable") from None
                message = "GitHub API is unavailable"
            else:
                status = response.status_code
                if status in expected:
                    return response
                message = f"GitHub API returned HTTP {status} for {method}"
                header = response.headers.get("retry-after", "").strip()
                reset = None
                if status == 403 and idempotent and not header:
                    reset = _rate_limit_reset(response.headers)
                rate_limited = status == 403 and (
                    ((idempotent or method == "POST") and bool(header)) or reset is not None
                )
                if status not in retry_statuses and not rate_limited:
                    if status == 403 and response.headers.get("x-ratelimit-remaining") == "0":
                        raise GitHubRateLimited(message)
                    raise GitHubError(message)
                retry_after = reset if reset is not None else retry_after_seconds(header)
            if delay is None or not wait_before_retry(delay, retry_after):
                raise GitHubUnavailable(message, retry_after) from None

    def pages(self, route: str, params: dict | None = None, *, key: str | None = None, page: int = 1) -> Iterator[Any]:
        query = dict(params or {}, per_page=PAGE_SIZE)
        while True:
            response = self.request("GET", route, params=dict(query, page=page))
            rows = response.json()
            yield from (rows[key] if key else rows)
            if "next" not in response.links:
                return
            page += 1

    def pull(self, number: int) -> Pull:
        return as_pull(self.request("GET", f"/pulls/{number}").json())

    def open_pulls(self) -> Iterator[Pull]:
        for data in self.pages("/pulls", OPEN_PULLS_QUERY):
            yield as_pull(data)

    def open_pulls_if_modified(self, etag: str | None = None) -> tuple[list[Pull], str | None]:
        response = self.request(
            "GET", "/pulls", params=dict(OPEN_PULLS_QUERY, per_page=PAGE_SIZE, page=1),
            expected=(200, 304), headers={"If-None-Match": etag} if etag else None,
        )
        if response.status_code == 304:
            return [], etag

        pulls = [as_pull(data) for data in response.json()]
        if "next" in response.links:
            pulls.extend(as_pull(data) for data in self.pages("/pulls", OPEN_PULLS_QUERY, page=2))
            return pulls, None
        # A full first page could gain a second page without changing its contents.
        return pulls, response.headers.get("etag") if len(pulls) < PAGE_SIZE else None

    def assert_open_head(self, pull: Pull) -> Pull:
        current = self.pull(pull.number)
        if current.state != "open" or (
            current.head, current.base, current.head_repo, current.head_ref, current.author, current.body,
        ) != (pull.head, pull.base, pull.head_repo, pull.head_ref, pull.author, pull.body):
            raise Superseded("PR closed or its submission information changed")
        return current

    def main_head(self) -> str:
        response = self.request("GET", "/git/ref/heads/main")
        try:
            sha = response.json()["object"]["sha"]
            if SHA.fullmatch(sha):
                return sha
        except (KeyError, TypeError, ValueError):
            pass
        raise GitHubError("GitHub returned an invalid main SHA")

    def papers_tree_sha(self, commit: str) -> str | None:
        try:
            tree = self.request("GET", f"/git/commits/{commit}").json()["tree"]["sha"]
            if not isinstance(tree, str) or not SHA.fullmatch(tree):
                raise GitHubError("GitHub returned an invalid commit tree SHA")
            snapshot = self.request("GET", f"/git/trees/{tree}").json()
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("tree"), list):
                raise GitHubError("GitHub returned an invalid Git tree")
            if snapshot.get("truncated"):
                raise GitHubError("GitHub returned an incomplete Git tree")
            entry = next(
                (item for item in snapshot["tree"] if isinstance(item, dict) and item.get("path") == "papers"),
                None,
            )
            if entry is None:
                return None
            sha = entry.get("sha")
            if entry.get("mode") != "040000" or not isinstance(sha, str) or not SHA.fullmatch(sha):
                raise GitHubError("GitHub returned an invalid papers tree entry")
            return sha
        except GitHubError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            raise GitHubError("GitHub returned an invalid papers tree payload") from None

    def main_advance_is_disjoint(self, old_sha: str | None, new_sha: str, manifest: Manifest) -> bool:
        """Accept verified unrelated manifest changes and regular README updates."""
        if not all(isinstance(sha, str) and SHA.fullmatch(sha) for sha in (old_sha, new_sha)):
            return False
        if old_sha == new_sha:
            return True
        own_path = f"papers/{manifest.slug}/manifest.json"
        try:
            commits, changes = self._manifest_compare(old_sha, new_sha)
            if own_path in changes:
                return False
            checked_blobs = {}
            parent = old_sha
            for commit in commits:
                # A range diff can hide changes that were reverted before its final commit.
                files = changes if len(commits) == 1 else self._manifest_compare(parent, commit)[1]
                if own_path in files:
                    return False
                for path, sha in files.items():
                    self.verify_blob(commit, path, sha)
                    if path != "README.md" and identity_matches(self._read_manifest_blob(path, sha), manifest):
                        return False
                checked_blobs.update(files)
                parent = commit
            return all(checked_blobs.get(path) == sha for path, sha in changes.items())
        except GitHubError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError):
            return False

    def _manifest_compare(self, old_sha: str, new_sha: str) -> tuple[list[str], dict[str, str]]:
        key = (old_sha, new_sha)
        if cached := self._compares.get(key):
            return list(cached[0]), dict(cached[1])
        response = self.request("GET", f"/compare/{old_sha}...{new_sha}", params={"per_page": COMPARE_COMMIT_LIMIT})
        comparison = parse_json(response.content)
        commits, files = comparison["commits"], comparison["files"]
        if (
            "next" in response.links or comparison.get("truncated") or comparison["status"] != "ahead"
            or comparison["base_commit"]["sha"] != old_sha or comparison["merge_base_commit"]["sha"] != old_sha
            or comparison["behind_by"] != 0 or not isinstance(commits, list)
            or not 1 <= len(commits) <= COMPARE_COMMIT_LIMIT
            or len(commits) != comparison["ahead_by"] or len(commits) != comparison["total_commits"]
            or not isinstance(files, list) or len(files) >= COMPARE_FILE_LIMIT
            or (len(commits) == 1 and not files)
        ):
            raise WireError("GitHub comparison is incomplete or does not show a main advance")
        shas = []
        cursor = old_sha
        for commit in commits:
            sha = commit["sha"]
            if not SHA.fullmatch(sha) or [parent["sha"] for parent in commit["parents"]] != [cursor]:
                raise WireError("GitHub comparison does not show a linear advance")
            shas.append(sha)
            cursor = sha
        if shas[-1] != new_sha:
            raise WireError("GitHub comparison disagrees with the requested main SHA")
        blobs = {}
        for entry in files:
            path, sha, status = entry["filename"], entry["sha"], entry["status"]
            allowed = status == "modified" if path == "README.md" else (
                MANIFEST_PATH.fullmatch(path) and status in {"added", "modified"}
            )
            if (
                not allowed or "previous_filename" in entry or not SHA.fullmatch(sha) or path in blobs
            ):
                raise WireError("Main changed outside of manifest and README updates")
            blobs[path] = sha
        self._cache_put(self._compares, key, (tuple(shas), dict(blobs)))
        return shas, blobs

    def submission(self, pull: Pull, *, require_regular: bool = False) -> Submission:
        changed = self.request("GET", f"/pulls/{pull.number}/files", params={"per_page": 2})
        files = changed.json()
        if len(files) != 1 or "next" in changed.links:
            raise WireError("A submission must change exactly one manifest")
        entry = files[0]
        path, sha = entry["filename"], entry["sha"]
        if not MANIFEST_PATH.fullmatch(path) or entry["status"] not in {"added", "modified"} or not SHA.fullmatch(sha):
            raise WireError("The change must add or modify papers/<slug>/manifest.json")
        if require_regular:
            self.verify_blob(pull.head, path, sha)
        return Submission(path, self._read_manifest_blob(path, sha))

    def _read_manifest_blob(self, path: str, sha: str) -> Manifest:
        key = (path, sha)
        if cached := self._manifests.get(key):
            return cached.model_copy(deep=True)
        blob = self.request("GET", f"/git/blobs/{sha}").json()
        if blob["encoding"] != "base64" or blob["size"] > MAX_MANIFEST_BYTES:
            raise WireError("Manifest is too large or unreadable")
        try:
            raw = base64.b64decode(blob["content"].replace("\n", ""), validate=True)
        except (ValueError, binascii.Error):
            raise GitHubError("GitHub returned an invalid Git blob") from None
        if len(raw) != blob["size"]:
            raise GitHubError("GitHub returned an incomplete Git blob")
        manifest = Manifest.read(raw)
        if path != f"papers/{manifest.slug}/manifest.json":
            raise WireError("Manifest directory disagrees with its slug")
        self._cache_put(self._manifests, key, manifest)
        return manifest.model_copy(deep=True)

    def _commit_tree_sha(self, commit: str) -> str:
        if cached := self._commit_trees.get(commit):
            return cached
        tree = self.request("GET", f"/git/commits/{commit}").json()["tree"]["sha"]
        if not isinstance(tree, str) or not SHA.fullmatch(tree):
            raise GitHubError("GitHub returned an invalid commit tree SHA")
        self._cache_put(self._commit_trees, commit, tree)
        return tree

    def _tree_entries(self, tree_sha: str) -> dict[str, tuple[str, str]]:
        if cached := self._trees.get(tree_sha):
            return cached
        snapshot = self.request("GET", f"/git/trees/{tree_sha}").json()
        if snapshot.get("truncated"):
            raise GitHubError("GitHub returned an incomplete Git tree")
        entries = {item["path"]: (item["mode"], item["sha"]) for item in snapshot["tree"]}
        self._cache_put(self._trees, tree_sha, entries)
        return entries

    def verify_blob(self, commit: str, path: str, sha: str) -> None:
        tree = self._commit_tree_sha(commit)
        parts = path.split("/")
        for index, part in enumerate(parts):
            entry = self._tree_entries(tree).get(part)
            last = index == len(parts) - 1
            if entry is None or entry[0] not in ({"100644", "100755"} if last else {"040000"}):
                raise WireError("Changed path must be a regular Git file at the pinned commit")
            tree = entry[1]
        if tree != sha:
            raise Superseded("The diff disagrees with the pinned Git tree")

    def open_submissions(self, exclude: int = 0) -> Iterator[tuple[Pull, Manifest]]:
        for pull in self.open_pulls():
            if pull.number == exclude:
                continue
            try:
                submission = self.submission(pull)
                current = self.assert_open_head(pull)
            except GitHubError:
                raise
            except WireError:
                continue
            yield current, submission.manifest

    def collisions(self, pull: Pull, manifest: Manifest) -> list[int]:
        return sorted(
            other.number for other, candidate in self.open_submissions(pull.number)
            if identity_matches(manifest, candidate)
        )

    def _mutate_open_pull(self, pull: Pull, method: str, route: str, **kwargs) -> httpx.Response:
        for delay in (*HTTP_BACKOFF, None):
            if self.assert_open_head(pull).labels != pull.labels:
                raise Superseded("PR labels changed")
            try:
                return self.request(method, route, backoff=(), **kwargs)
            except GitHubUnavailable as exc:
                if delay is None or not wait_before_retry(delay, exc.retry_after):
                    raise

    def replace_labels(self, pull: Pull, remove: tuple[str, ...], add: tuple[str, ...] = ()) -> None:
        current = self.assert_open_head(pull)
        for label in sorted(current.labels.intersection(remove).difference(add)):
            self._mutate_open_pull(
                current, "DELETE", f"/issues/{pull.number}/labels/{quote(label, safe='')}", expected=(200, 204, 404),
            )
            current = replace(current, labels=current.labels - {label})
        if add:
            self._mutate_open_pull(current, "POST", f"/issues/{pull.number}/labels", json={"labels": list(add)})

    def comment(self, number: int, marker: str, body: str) -> None:
        comments = self.pages(f"/issues/{number}/comments")
        for item in comments:
            # A contributor may quote the marker, but cannot impersonate our signed-in writer.
            if (
                (item.get("user") or {}).get("type") in {"Bot", "User"}
                and (item.get("body") or "").startswith(marker)
                and self._owns_comment(item)
            ):
                if body != item["body"]:
                    self.request("PATCH", f"/issues/comments/{item['id']}", json={"body": body})
                return
        self.request("POST", f"/issues/{number}/comments", expected=(201,), json={"body": body})

    def _owns_comment(self, item: dict) -> bool:
        writer = os.getenv("GITHUB_COMMENT_LOGIN", "github-actions[bot]")
        login = (item.get("user") or {}).get("login")
        return isinstance(login, str) and login.lower() == writer.lower()

    def start_gate(self, pull: Pull) -> int:
        return self.request("POST", "/check-runs", expected=(201,), json={
            "name": GATE_CHECK, "head_sha": pull.head, "status": "in_progress",
            "external_id": f"{GATE_MARKER}:pr:{pull.number}",
        }).json()["id"]

    def finish_gate(self, check: int, conclusion: str, title: str, result: dict) -> None:
        self.request("PATCH", f"/check-runs/{check}", json={
            "status": "completed", "conclusion": conclusion,
            "output": {"title": title, "summary": wire_json(result).decode()},
        })

    def latest_gate(self, pull: Pull) -> dict | None:
        runs = self.pages(f"/commits/{pull.head}/check-runs", {"check_name": GATE_CHECK, "filter": "all"},
                          key="check_runs")
        matches = [
            run for run in runs
            if run.get("head_sha") == pull.head and run.get("name") == GATE_CHECK
            and (run.get("app") or {}).get("slug") == ACTION_APP
            and run.get("external_id") == f"{GATE_MARKER}:pr:{pull.number}"
        ]
        return max(matches, key=lambda run: run["id"], default=None)

    def squash_merge(self, pull: Pull) -> bool:
        # The reviewer revalidates the winner and main before each merge request.
        response = self.request("PUT", f"/pulls/{pull.number}/merge", expected=(200, 405, 409), backoff=(), json={
            "merge_method": "squash", "sha": pull.head,
        })
        return response.is_success and bool(response.json().get("merged"))

    def close_pull(self, pull: Pull) -> bool:
        response = self._mutate_open_pull(
            pull, "PATCH", f"/pulls/{pull.number}", expected=(200, 422), json={"state": "closed"},
        )
        return response.status_code == 200 and response.json().get("state") == "closed"


def collision_comment(github: GitHub, number: int, other: int, message: str) -> None:
    marker = f"<!-- paperflow-collision-v1 pr-{other} -->"
    link = f"https://github.com/{github.repo}/pull/{other}"
    github.comment(number, marker, f"{marker}\n\n{message} [#{other}]({link}).")


def gate_evidence(github: GitHub, pull: Pull, *, conclusion: str = "success") -> tuple[int, dict] | None:
    run = github.latest_gate(pull)
    if not run or run.get("status") != "completed" or run.get("conclusion") != conclusion:
        return None
    try:
        record = parse_json(run["output"]["summary"])
    except (KeyError, TypeError, WireError):
        return None
    status = {"success": "passed", "failure": "failed"}[conclusion]
    if (not isinstance(record, dict) or record.get("status") != status
            or record.get("head_sha") != pull.head or record.get("pr") != pull.number):
        return None
    return run["id"], record


def review_evidence(github: GitHub, pull: Pull) -> dict | None:
    for item in github.pages(f"/issues/{pull.number}/comments"):
        header = (item.get("body") or "").partition("\n")[0].rstrip("\r")
        if not header.startswith(REVIEW_MARKER) or not header.endswith(" -->") or not github._owns_comment(item):
            continue
        try:
            record = parse_json(header[len(REVIEW_MARKER):-len(" -->")])
        except WireError:
            # Older review comments stored only the head SHA.
            continue
        if not isinstance(record, dict) or record.get("head_sha") != pull.head:
            continue
        scores = [record.get(field) for field in REVIEW_SCORE_FIELDS]
        if any(type(score) is not int or not 1 <= score <= 5 for score in scores):
            continue
        verdict, sufficient, total = record.get("verdict"), record.get("sufficient"), record.get("total_score")
        if (verdict not in ("pass", "needs_human", "reject") or type(sufficient) is not bool
                or type(total) is not int or total != sum(scores)
                or (sufficient and (verdict != "pass" or min(scores) < 4))):
            continue
        return record
    return None


def merged_gate(github: GitHub, root: Path, manifest: Manifest) -> dict:
    """Recover the gate's resolved version and provenance from the commit that installed a manifest."""
    path = f"papers/{manifest.slug}/manifest.json"
    try:
        commit = subprocess.check_output(
            ["git", "log", "--first-parent", "-1", "--format=%H", "--", path], cwd=root, text=True,
        ).strip()
    except subprocess.CalledProcessError:
        raise GitHubError("Cannot find manifest history") from None
    if not SHA.fullmatch(commit):
        raise GitHubError("No commit for the manifest on main")
    for candidate in github.pages(f"/commits/{commit}/pulls"):
        pull = github.pull(candidate["number"])
        if not pull.merged or pull.base != "main":
            continue
        gate = gate_evidence(github, pull)
        if (gate is not None and gate[1].get("revision") == manifest.revision
                and gate[1].get("staging_id") == manifest.staging_id and gate[1].get("zero_scripts") is True):
            return gate[1]
    raise GitHubError("Merged staged manifest has no successful gate for its revision")
