import base64

import httpx
import pytest

from scripts.common import WireError, wire_json
from scripts.github import (
    COMPARE_COMMIT_LIMIT, GATE_MARKER, REVIEW_MARKER, GitHub, GitHubError, GitHubRateLimited, Pull, Superseded,
    as_pull, gate_evidence, review_evidence,
)
from tests.conftest import ADVANCED_MAIN, GITHUB_BASE, HEAD, compare_json

BASE = GITHUB_BASE
OTHER_HEAD = "b" * 40
BLOB = "c" * 40


@pytest.mark.parametrize("method", ["GET", "HEAD", "PUT", "DELETE", "PATCH"])
def test_idempotent_github_requests_retry_transport_errors_and_overload(respx_mock, retry_sleeps, method):
    route = respx_mock.request(method, f"{BASE}/test").mock(side_effect=[
        httpx.ReadTimeout("temporary"),
        httpx.Response(500),
        httpx.Response(504, headers={"Retry-After": "45"}),
        httpx.Response(200),
    ])
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").request(method, "/test").status_code == 200
    assert route.call_count == 4 and retry_sleeps == [5, 15, 45]


@pytest.mark.parametrize(("method", "headers", "delay"), [
    ("GET", {"Retry-After": "22"}, 22),
    ("POST", {"Retry-After": "22"}, 22),
    ("GET", {"Retry-After": ""}, None),
    ("POST", {"Retry-After": "  "}, None),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1030"}, 30),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "998"}, 5),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "939"}, None),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1061"}, None),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1030", "Retry-After": "  "}, 30),
    ("GET", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "invalid"}, None),
    ("GET", {"X-RateLimit-Remaining": "1", "X-RateLimit-Reset": "1030"}, None),
    ("POST", {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1030"}, None),
])
def test_github_forbidden_retries_require_rate_limit_evidence(respx_mock, monkeypatch, retry_sleeps, method, headers, delay):
    monkeypatch.setattr("scripts.github.time", lambda: 1000)
    route = respx_mock.request(method, f"{BASE}/test").mock(side_effect=[
        httpx.Response(403, headers=headers), httpx.Response(200),
    ])
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        if delay is None:
            with pytest.raises(GitHubError, match="HTTP 403"):
                github.request(method, "/test")
        else:
            assert github.request(method, "/test").status_code == 200
    assert route.call_count == (1 if delay is None else 2)
    assert retry_sleeps == ([] if delay is None else [delay])


@pytest.mark.parametrize("response", [httpx.ConnectError("temporary"), 500, 502, 504])
def test_github_post_never_replays_ambiguous_failure(respx_mock, retry_sleeps, response):
    if isinstance(response, int):
        response = httpx.Response(response)
    route = respx_mock.post(f"{BASE}/check-runs").mock(side_effect=[response, httpx.Response(201)])
    with httpx.Client() as http, pytest.raises(GitHubError):
        GitHub(http, "paperflow/library", "fixture").request("POST", "/check-runs", expected=(201,))
    assert route.call_count == 1 and retry_sleeps == []


def test_github_post_retries_explicit_throttling_and_overload(respx_mock, retry_sleeps):
    route = respx_mock.post(f"{BASE}/check-runs").mock(side_effect=[
        httpx.Response(429),
        httpx.Response(503, headers={"Retry-After": "25"}),
        httpx.Response(429),
        httpx.Response(201),
    ])
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        assert github.request("POST", "/check-runs", expected=(201,)).status_code == 201
    assert route.call_count == 4 and retry_sleeps == [5, 25, 30]


def test_github_expected_status_skips_retry_even_on_rate_limit(respx_mock, retry_sleeps):
    route = respx_mock.get(f"{BASE}/test").respond(429, headers={"Retry-After": "20"})
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").request("GET", "/test", expected=(429,)).status_code == 429
    assert route.call_count == 1 and retry_sleeps == []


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
    respx_mock.get(f"{BASE}/pulls/5").respond(json=pull_json())
    route = respx_mock.patch(f"{BASE}/pulls/5").respond(status, json={"state": state})
    with httpx.Client() as http:
        assert GitHub(http, "paperflow/library", "fixture").close_pull(as_pull(pull_json())) is closed
    assert route.calls.last.request.content == b'{"state":"closed"}'


@pytest.mark.parametrize(("method", "route", "result"), [
    ("PATCH", "/pulls/5", httpx.Response(200, json={"state": "closed"})),
    ("DELETE", "/issues/5/labels/gate%3Afailed", httpx.Response(204)),
    ("POST", "/issues/5/labels", httpx.Response(200, json=[])),
])
@pytest.mark.parametrize("change", [None, "head", "labels"])
def test_pull_mutations_revalidate_head_and_labels_before_retry(
    respx_mock, retry_sleeps, method, route, result, change,
):
    original = pull_json(labels=("gate:failed",))
    fresh = pull_json(
        head=OTHER_HEAD if change == "head" else HEAD,
        labels=("gate:passed",) if change == "labels" else ("gate:failed",),
    )
    mutation = respx_mock.request(method, BASE + route).mock(side_effect=[
        httpx.Response(503, headers={"Retry-After": "12"}), result,
    ])
    respx_mock.get(f"{BASE}/pulls/5").mock(
        side_effect=lambda _: httpx.Response(200, json=fresh if mutation.called else original),
    )

    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        pull = as_pull(original)

        def mutate():
            if method == "PATCH":
                assert github.close_pull(pull)
            elif method == "DELETE":
                github.replace_labels(pull, ("gate:failed",))
            else:
                github.replace_labels(pull, (), ("ai-review:done",))

        if change:
            with pytest.raises(Superseded):
                mutate()
        else:
            mutate()
    assert mutation.call_count == (1 if change else 2)
    assert retry_sleeps == [12]


def test_replace_labels_checks_against_its_own_successful_deletion(respx_mock):
    original = pull_json(labels=("gate:failed", "other"))
    removed = respx_mock.delete(f"{BASE}/issues/5/labels/gate%3Afailed").respond(204)
    respx_mock.get(f"{BASE}/pulls/5").mock(
        side_effect=lambda _: httpx.Response(200, json=pull_json(labels=("other",)) if removed.called else original),
    )
    added = respx_mock.post(f"{BASE}/issues/5/labels").respond(json=[])
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        github.replace_labels(as_pull(original), ("gate:failed",), ("gate:passed",))
    assert removed.call_count == added.call_count == 1
    assert added.calls.last.request.content == b'{"labels":["gate:passed"]}'


REVIEW_RECORD = {
    "head_sha": HEAD, "verdict": "pass", "sufficient": True, "total_score": 14,
    "translation_accuracy": 5, "terminology_consistency": 4, "insight_fidelity": 5,
}


@pytest.mark.parametrize("owned", [False, True])
def test_review_evidence_ignores_spoofed_and_legacy_comments(respx_mock, monkeypatch, owned):
    monkeypatch.delenv("GITHUB_COMMENT_LOGIN", raising=False)
    forged = dict(REVIEW_RECORD, total_score=15, terminology_consistency=5)
    legacy = dict(REVIEW_RECORD, total_score=19, safety_clean=5)
    comments = [
        {"user": {"login": "contributor"}, "body": f"{REVIEW_MARKER}{wire_json(forged).decode()} -->"},
        {"user": {"login": "github-actions[bot]"}, "body": f"{REVIEW_MARKER}{HEAD} -->\n\nLegacy review"},
        {"user": {"login": "github-actions[bot]"}, "body": f"{REVIEW_MARKER}{wire_json(legacy).decode()} -->"},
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
    ("insight_fidelity", 6), ("insight_fidelity", 5.0), ("total_score", 15), ("total_score", 16), ("sufficient", "true"),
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
    commits = ([f"{i:040x}" for i in range(COMPARE_COMMIT_LIMIT)] if problem == "commit_limit" else []) + [ADVANCED_MAIN]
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
    assert compare.calls.last.request.url.params["per_page"] == str(COMPARE_COMMIT_LIMIT)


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


def test_main_advance_caches_immutable_git_lookups_across_calls(make_submission, mock_main_advance, respx_mock):
    manifest_a, _ = make_submission(key="arxiv:2501.12948")
    manifest_b, _ = make_submission(key="arxiv:2501.12950")
    compare = mock_main_advance("disjoint", manifest_a)
    with httpx.Client() as http:
        github = GitHub(http, "paperflow/library", "fixture")
        assert github.main_advance_is_disjoint(HEAD, ADVANCED_MAIN, manifest_a)
        first_calls = len(respx_mock.calls)
        assert github.main_advance_is_disjoint(HEAD, ADVANCED_MAIN, manifest_b)
        assert len(respx_mock.calls) == first_calls
    assert compare.call_count == 1


def test_github_primary_rate_limit_raises_rate_limited_error(respx_mock, monkeypatch):
    monkeypatch.setattr("scripts.github.time", lambda: 1000)
    respx_mock.get(f"{BASE}/test").respond(
        403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "4600"},
    )
    with httpx.Client() as http, pytest.raises(GitHubRateLimited, match="HTTP 403"):
        GitHub(http, "paperflow/library", "fixture").request("GET", "/test")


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
