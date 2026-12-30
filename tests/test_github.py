import base64

import httpx
import pytest

from scripts.common import WireError
from scripts.github import GATE_MARKER, GitHub, Pull, gate_evidence
from tests.conftest import HEAD

BASE = "https://api.github.com/repos/paperflow/library"
OTHER_HEAD = "b" * 40
BLOB = "c" * 40


def pull_json(number=5, head=HEAD, labels=()):
    return {
        "number": number, "state": "open", "merged": False,
        "base": {"ref": "main"},
        "head": {"sha": head, "repo": {"full_name": "paperflow/library"}, "ref": "submit"},
        "user": {"login": "paperflow-app[bot]", "type": "Bot"},
        "labels": [{"name": label} for label in labels],
    }


@pytest.mark.parametrize("entries", [
    [], [{"filename": "README.md", "sha": BLOB, "status": "modified"}],
    [{"filename": "papers/x/manifest.json", "sha": BLOB, "status": "removed"}],
    [{"filename": "papers/x/manifest.json", "sha": BLOB, "status": "renamed"}],
    [{"filename": "papers/x/manifest.json", "sha": BLOB, "status": "added"}] * 2,
])
def test_diff_confinement(respx_mock, entries):
    respx_mock.get(f"{BASE}/pulls/5/files").respond(json=entries)
    pull = Pull(5, HEAD, "main", "paperflow/library", "submit", "app[bot]", "Bot", "", "open", False, frozenset())
    with httpx.Client() as http, pytest.raises(WireError):
        GitHub(http, "paperflow/library", "fixture").submission(pull)


def test_detect_colliding_open_pr_by_secondary_doi(make_submission, respx_mock):
    manifest, _ = make_submission(doi="10.1234/test")
    alternate, root = make_submission(key="doi:10.1234/test")
    raw = (root / "manifest.json").read_bytes()
    respx_mock.get(f"{BASE}/pulls").respond(json=[pull_json(), pull_json(6, OTHER_HEAD)])
    respx_mock.get(f"{BASE}/pulls/6").respond(json=pull_json(6, OTHER_HEAD))
    respx_mock.get(f"{BASE}/pulls/6/files").respond(json=[{
        "filename": f"papers/{alternate.slug}/manifest.json", "sha": BLOB, "status": "added",
    }])
    respx_mock.get(f"{BASE}/git/blobs/{BLOB}").respond(json={
        "encoding": "base64", "size": len(raw), "content": base64.b64encode(raw).decode(),
    })
    pull = Pull(5, HEAD, "main", "paperflow/library", "submit", "app[bot]", "Bot", "", "open", False, frozenset())
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").collisions(pull, manifest) == [6]


@pytest.mark.parametrize("latest_status", ["in_progress", "completed"])
def test_latest_trusted_head_bound_gate(respx_mock, latest_status):
    result = '{"status":"passed","pr":5,"head_sha":"' + HEAD + '"}'
    test_run = {
        "head_sha": HEAD, "name": "gate", "status": "completed", "conclusion": "success",
        "app": {"slug": "github-actions"}, "external_id": f"{GATE_MARKER}:pr:5", "output": {"summary": result},
    }
    respx_mock.get(f"{BASE}/commits/{HEAD}/check-runs").respond(json={"check_runs": [
        dict(test_run, id=1),
        dict(test_run, id=2, status=latest_status),
        dict(test_run, id=3, app={"slug": "another-app"}),
        dict(test_run, id=4, head_sha=OTHER_HEAD),
        dict(test_run, id=5, external_id=f"{GATE_MARKER}:pr:6"),
    ]})
    pull = Pull(5, HEAD, "main", "paperflow/library", "submit", "app[bot]", "Bot", "", "open", False, frozenset())
    with httpx.Client() as http:
        evidence = gate_evidence(GitHub(http, "paperflow/library", "fixture"), pull)
    if latest_status == "completed":
        assert evidence[0] == 2
    else:
        assert evidence is None


def test_squash_merge_is_pinned_to_head(respx_mock):
    route = respx_mock.put(f"{BASE}/pulls/5/merge").respond(json={"merged": True})
    pull = Pull(5, HEAD, "main", "paperflow/library", "submit", "app[bot]", "Bot", "", "open", False, frozenset())
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").squash_merge(pull)
    assert route.calls.last.request.content == f'{{"merge_method":"squash","sha":"{HEAD}"}}'.encode()


def test_idempotent_comment_ignores_spoofed_user_marker(respx_mock):
    body = "<!-- marker -->\n\nnew"
    comments = [
        {"id": 77, "author_association": "NONE", "user": {"type": "User", "login": "contributor"},
         "body": "<!-- marker -->"},
        {"id": 88, "author_association": "NONE", "user": {"type": "Bot", "login": "github-actions[bot]"},
         "body": "<!-- marker -->\n\nold"},
    ]
    respx_mock.get(f"{BASE}/issues/5/comments").respond(json=comments)
    patch = respx_mock.patch(f"{BASE}/issues/comments/88").respond(json={})
    with httpx.Client() as http:
        GitHub(http, "paperflow/library", "fixture").comment(5, "<!-- marker -->", body)
    assert patch.called
