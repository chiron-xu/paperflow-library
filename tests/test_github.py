import base64

import httpx
import pytest

from scripts.common import WireError, wire_json
from scripts.github import GATE_MARKER, REVIEW_MARKER, GitHub, GitHubError, Pull, as_pull, gate_evidence, review_evidence
from tests.conftest import ADVANCED_MAIN, GITHUB_BASE, HEAD, compare_json

BASE = GITHUB_BASE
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
    respx_mock.get(f"{BASE}/pulls/6").respond(json=pull_json(6, OTHER_HEAD, ("gate:passed",)))
    respx_mock.get(f"{BASE}/pulls/6/files").respond(json=[{
        "filename": f"papers/{alternate.slug}/manifest.json", "sha": BLOB, "status": "added",
    }])
    respx_mock.get(f"{BASE}/git/blobs/{BLOB}").respond(json={
        "encoding": "base64", "size": len(raw), "content": base64.b64encode(raw).decode(),
    })
    pull = Pull(5, HEAD, "main", "paperflow/library", "submit", "app[bot]", "Bot", "", "open", False, frozenset())
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        assert github.collisions(pull, manifest) == [6]
        (peer, _), = github.open_submissions(exclude=5)
        assert peer.labels == {"gate:passed"}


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


@pytest.mark.parametrize(("status", "state", "closed"), [(200, "closed", True), (200, "open", False), (422, None, False)])
def test_close_pull_response(respx_mock, status, state, closed):
    route = respx_mock.patch(f"{BASE}/pulls/5").respond(status, json={"state": state})
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").close_pull(as_pull(pull_json())) is closed
    assert route.calls.last.request.content == b'{"state":"closed"}'


REVIEW_RECORD = {
    "head_sha": HEAD, "verdict": "pass", "sufficient": True, "total_score": 19,
    "translation_accuracy": 5, "terminology_consistency": 4, "insight_fidelity": 5, "safety_clean": 5,
}


@pytest.mark.parametrize("owned", [False, True])
def test_review_evidence_ignores_spoofed_comments_and_accepts_legacy_format(respx_mock, monkeypatch, owned):
    monkeypatch.delenv("GITHUB_COMMENT_LOGIN", raising=False)
    forged = dict(REVIEW_RECORD, total_score=20, terminology_consistency=5)
    comments = [
        {"user": {"login": "contributor"}, "body": f"{REVIEW_MARKER}{wire_json(forged).decode()} -->"},
        {"user": {"login": "github-actions[bot]"}, "body": f"{REVIEW_MARKER}{HEAD} -->\n\nLegacy review"},
    ]
    if owned:
        comments.append({"user": {"login": "github-actions[bot]"},
                         "body": f"{REVIEW_MARKER}{wire_json(REVIEW_RECORD).decode()} -->\n\nNew review"})
    respx_mock.get(f"{BASE}/issues/5/comments").respond(json=comments)
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        assert review_evidence(github, as_pull(pull_json())) == (REVIEW_RECORD if owned else None)


@pytest.mark.parametrize(("field", "value"), [
    ("head_sha", OTHER_HEAD), ("translation_accuracy", True), ("terminology_consistency", 0),
    ("insight_fidelity", 6), ("safety_clean", 5.0), ("total_score", 20), ("sufficient", "true"),
    ("verdict", "needs_human"),
])
def test_review_evidence_rejects_stale_or_invalid_metadata(respx_mock, monkeypatch, field, value):
    monkeypatch.setenv("GITHUB_COMMENT_LOGIN", "paperflow-reviewer[bot]")
    record = REVIEW_RECORD | {field: value}
    respx_mock.get(f"{BASE}/issues/5/comments").respond(json=[
        {"user": {"login": "paperflow-reviewer[bot]"}, "body": f"{REVIEW_MARKER}{wire_json(record).decode()} -->"},
    ])
    with httpx.Client() as http:
        assert review_evidence(GitHub(http, "paperflow/library", "fixture"), as_pull(pull_json())) is None


@pytest.mark.parametrize("change", ["disjoint", "reverted_workflow", "transient_identity"])
def test_main_advance_examines_intervening_commits(make_submission, mock_manifest_at, respx_mock, change):
    manifest, _ = make_submission()
    changed, _ = make_submission(key="doi:10.1234/test")
    middle = "d" * 40
    final_blob = "e" * 40
    filename = f"papers/{changed.slug}/manifest.json"
    added = {"filename": filename, "status": "added", "sha": BLOB}
    modified = dict(added, status="modified", sha=final_blob)
    first_files = [added]
    if change == "reverted_workflow":
        first_files.append({"filename": ".github/workflows/pr-gate.yml", "status": "modified", "sha": BLOB})
    if change == "transient_identity":
        intermediate = changed.model_copy(update={"arxiv_id": manifest.arxiv_id})
    else:
        intermediate = changed
    respx_mock.get(f"{BASE}/compare/{HEAD}...{ADVANCED_MAIN}").respond(
        json=compare_json(HEAD, [middle, ADVANCED_MAIN], [dict(modified, status="added")]),
    )
    first = respx_mock.get(f"{BASE}/compare/{HEAD}...{middle}").respond(json=compare_json(HEAD, [middle], first_files))
    respx_mock.get(f"{BASE}/compare/{middle}...{ADVANCED_MAIN}").respond(
        json=compare_json(middle, [ADVANCED_MAIN], [modified]),
    )
    mock_manifest_at(middle, intermediate, BLOB)
    final_manifest = mock_manifest_at(ADVANCED_MAIN, changed, final_blob)
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").main_advance_is_disjoint(
            HEAD, ADVANCED_MAIN, manifest,
        ) == (change == "disjoint")
    assert first.called
    assert final_manifest.called == (change == "disjoint")


@pytest.mark.parametrize("problem", ["pagination", "file_limit", "commit_limit", "not_ahead", "nonlinear", "truncated"])
def test_main_advance_rejects_unverifiable_history(make_submission, respx_mock, problem):
    manifest, _ = make_submission()
    entries = [{"filename": f"papers/arxiv_2501.{i:05}/manifest.json", "status": "added", "sha": BLOB}
               for i in range(300 if problem == "file_limit" else 1)]
    commits = ([f"{i:040x}" for i in range(20)] if problem == "commit_limit" else []) + [ADVANCED_MAIN]
    data = compare_json(HEAD, commits, entries)
    compare = respx_mock.get(f"{BASE}/compare/{HEAD}...{ADVANCED_MAIN}")
    headers = {}
    if problem == "pagination":
        headers["Link"] = f'<{BASE}/compare/{HEAD}...{ADVANCED_MAIN}?page=2>; rel="next"'
    if problem == "not_ahead":
        data["status"] = "diverged"
    if problem == "nonlinear":
        data["commits"][0]["parents"].append({"sha": "d" * 40})
    if problem == "truncated":
        data["truncated"] = True
    compare.respond(json=data, headers=headers)

    with httpx.Client() as http:
        assert not GitHub(http, "paperflow/library", "fixture").main_advance_is_disjoint(HEAD, ADVANCED_MAIN, manifest)
    assert len(respx_mock.calls) == 1
    assert compare.calls.last.request.url.params["per_page"] == "20"


@pytest.mark.parametrize("status", [429, 502, None])
def test_main_advance_reports_transient_git_api_errors(make_submission, respx_mock, status):
    manifest, _ = make_submission()
    compare = respx_mock.get(f"{BASE}/compare/{HEAD}...{ADVANCED_MAIN}")
    if status is None:
        compare.mock(side_effect=httpx.ReadTimeout("fixture timeout"))
    else:
        compare.respond(status)
    error = "GitHub API is unavailable" if status is None else f"GitHub API returned HTTP {status}"
    with httpx.Client() as http, pytest.raises(GitHubError, match=error):
        GitHub(http, "paperflow/library", "fixture").main_advance_is_disjoint(HEAD, ADVANCED_MAIN, manifest)


@pytest.mark.parametrize(("status", "mode", "with_manifest", "previous", "allowed"), [
    ("modified", "100644", False, False, True),
    ("modified", "100644", True, False, True),
    ("modified", "120000", False, False, False),
    ("added", "100644", False, False, False),
    ("modified", "100644", False, True, False),
])
def test_main_advance_accepts_only_regular_modified_readme(
    make_submission, mock_manifest_at, respx_mock, status, mode, with_manifest, previous, allowed,
):
    manifest, _ = make_submission()
    readme_blob = "e" * 40
    readme = {"filename": "README.md", "status": status, "sha": readme_blob}
    if previous:
        readme["previous_filename"] = "other.md"
    entries = [readme]
    root_entry = {"path": "README.md", "sha": readme_blob, "mode": mode}
    if with_manifest:
        disjoint, _ = make_submission(key="arxiv:2501.12949")
        entries.append({"filename": f"papers/{disjoint.slug}/manifest.json", "status": "added", "sha": BLOB})
        mock_manifest_at(ADVANCED_MAIN, disjoint, BLOB, root_entries=[root_entry])
    else:
        root = "d" * 40
        respx_mock.get(f"{BASE}/git/commits/{ADVANCED_MAIN}").respond(json={"tree": {"sha": root}})
        respx_mock.get(f"{BASE}/git/trees/{root}").respond(json={"truncated": False, "tree": [root_entry]})
    respx_mock.get(f"{BASE}/compare/{HEAD}...{ADVANCED_MAIN}").respond(json=compare_json(HEAD, [ADVANCED_MAIN], entries))
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").main_advance_is_disjoint(
            HEAD, ADVANCED_MAIN, manifest,
        ) is allowed


@pytest.mark.parametrize("change", ["non_manifest", "symlink"])
def test_main_advance_requires_regular_manifest_files(make_submission, mock_main_advance, change):
    manifest, _ = make_submission()
    compare = mock_main_advance(change, manifest)
    with httpx.Client() as http:
        assert not GitHub(http, "paperflow/library", "fixture").main_advance_is_disjoint(HEAD, ADVANCED_MAIN, manifest)
    assert compare.called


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


def test_papers_tree_sha_returns_directory_sha_or_none(respx_mock):
    root, papers = "c" * 40, "d" * 40
    respx_mock.get(f"{BASE}/git/commits/{HEAD}").respond(json={"tree": {"sha": root}})
    respx_mock.get(f"{BASE}/git/trees/{root}").respond(json={
        "truncated": False,
        "tree": [{"path": "README.md", "mode": "100644", "sha": BLOB}, {"path": "papers", "mode": "040000", "sha": papers}],
    })
    respx_mock.get(f"{BASE}/git/commits/{ADVANCED_MAIN}").respond(json={"tree": {"sha": "e" * 40}})
    respx_mock.get(f"{BASE}/git/trees/{'e' * 40}").respond(json={"truncated": False, "tree": []})
    with httpx.Client() as http:
        gh = GitHub(http, "paperflow/library", "fixture")
        assert gh.papers_tree_sha(HEAD) == papers
        assert gh.papers_tree_sha(ADVANCED_MAIN) is None


@pytest.mark.parametrize("commit_body,tree_body", [
    ({"tree": {"sha": "bad"}}, None),
    ({"tree": {"sha": "c" * 40}}, {"truncated": True, "tree": []}),
    ({"tree": {"sha": "c" * 40}}, {"truncated": False, "tree": [{"path": "papers", "mode": "100644", "sha": BLOB}]}),
    ({"tree": {"sha": "c" * 40}}, {"truncated": False, "tree": [{"path": "papers", "mode": "040000", "sha": 123}]}),
    ({"unexpected": True}, None),
])
def test_papers_tree_sha_rejects_malformed_or_truncated_payloads(respx_mock, commit_body, tree_body):
    respx_mock.get(f"{BASE}/git/commits/{HEAD}").respond(json=commit_body)
    if tree_body is not None:
        respx_mock.get(f"{BASE}/git/trees/{'c' * 40}").respond(json=tree_body)
    with httpx.Client() as http:
        with pytest.raises(GitHubError):
            GitHub(http, "paperflow/library", "fixture").papers_tree_sha(HEAD)
