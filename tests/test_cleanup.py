from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts.common import wire_json
from scripts.github import Pull, Superseded
from scripts.pr_cleanup import cleanup
from tests.conftest import ANON_STAGING, HEAD, STAGING


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize(("github_login", "staging", "body"), [
    ("Reader-One", STAGING, "Submitted by @Reader-One through PaperFlow."),
    (None, ANON_STAGING, "Submitted anonymously through PaperFlow."),
], ids=["github", "anonymous"])
def test_cleanup_keeps_merged_staging_but_retires_preview(make_submission, monkeypatch, merged, github_login, staging, body):
    manifest, _ = make_submission(github_login=github_login, staging=staging)
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", body, "closed", merged, frozenset())
    github = Mock(repo="paperflow/library")
    github.pull.return_value = pull
    github.submission.return_value = SimpleNamespace(manifest=manifest)
    github.open_submissions.return_value = []
    storage = Mock()
    staged = f"staging/{manifest.staging_id}/bundle.json"
    storage.list_objects_v2.return_value = [SimpleNamespace(key=staged)]
    monkeypatch.setenv("SUBMISSION_APP_LOGIN", pull.author)
    monkeypatch.setattr("scripts.pr_cleanup.load_manifests", lambda _: [])
    assert cleanup(github, storage, 17, HEAD, failed=False, bucket="staging") == (0 if merged else 1)
    expected = [call("staging", "preview-index/pr-17.json")]
    if not merged:
        storage.list_objects_v2.assert_called_once_with("staging", prefix=f"staging/{staging}/")
        expected.append(call("staging", staged))
    assert storage.delete_object.call_args_list == expected


@pytest.mark.parametrize("change", ["new-head", "merged", "normal-open"])
def test_cleanup_skips_ineligible_initial_pr(make_submission, change):
    manifest, _ = make_submission()
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted by @Reader-One through PaperFlow.", "open", False, frozenset())
    github, store = Mock(), Mock()
    github.pull.return_value = replace(pull, head="b" * 40 if change == "new-head" else HEAD,
                                       merged=change == "merged", state="closed" if change == "merged" else "open")
    assert cleanup(github, store, 17, HEAD, failed=change != "normal-open", bucket="staging") == 0
    store.delete_object.assert_not_called()


@pytest.fixture
def failed_submission(make_submission, monkeypatch):
    manifest, _ = make_submission()
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted by @Reader-One through PaperFlow.",
                "closed", False, frozenset({"gate:failed"}))
    github = Mock(repo=pull.head_repo)
    github.submission.return_value = SimpleNamespace(manifest=manifest)
    github.open_submissions.return_value = []
    github.latest_gate.return_value = {
        "id": 15, "status": "completed", "conclusion": "failure",
        "output": {"summary": wire_json({
            "head_sha": pull.head, "pr": pull.number, "status": "failed", "staging_id": manifest.staging_id,
        }).decode()},
    }
    storage = Mock()
    prefix = f"staging/{manifest.staging_id}/"
    storage.list_objects_v2.return_value = [SimpleNamespace(key=prefix + "bundle.json")]
    monkeypatch.setenv("SUBMISSION_APP_LOGIN", pull.author)
    monkeypatch.setattr("scripts.pr_cleanup.load_manifests", lambda _: [])
    return pull, github, storage, prefix


@pytest.mark.parametrize("initial_state", ["open", "closed"])
def test_failed_cleanup_deletes_staging_for_closed_pr(failed_submission, initial_state):
    pull, github, storage, prefix = failed_submission
    initial = replace(pull, state=initial_state)
    github.pull.side_effect = [initial, pull]
    assert cleanup(github, storage, pull.number, HEAD, failed=True, bucket="staging") == 1
    assert github.latest_gate.call_args_list == [call(initial), call(pull)]
    storage.list_objects_v2.assert_called_once_with("staging", prefix=prefix)
    assert storage.delete_object.call_args_list == [
        call("staging", "preview-index/pr-17.json"),
        call("staging", prefix + "bundle.json"),
    ]


@pytest.mark.parametrize("updates", [
    {"head": "b" * 40}, {"merged": True}, {"state": "open"},
], ids=["new-head", "merged", "reopened"])
def test_failed_cleanup_cannot_delete_staging_if_pr_changes(failed_submission, updates):
    pull, github, storage, _ = failed_submission
    github.pull.side_effect = [pull, replace(pull, **updates)]
    with pytest.raises(Superseded, match="PR changed"):
        cleanup(github, storage, pull.number, HEAD, failed=True, bucket="staging")
    storage.delete_object.assert_called_once_with("staging", "preview-index/pr-17.json")


def test_failed_cleanup_requires_same_failed_gate_at_delete(failed_submission):
    pull, github, storage, _ = failed_submission
    github.pull.return_value = pull
    gate = github.latest_gate.return_value
    github.latest_gate.side_effect = [gate, dict(gate, id=gate["id"] + 1)]
    assert cleanup(github, storage, pull.number, HEAD, failed=True, bucket="staging") == 0
    storage.delete_object.assert_called_once_with("staging", "preview-index/pr-17.json")
