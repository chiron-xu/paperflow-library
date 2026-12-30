from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts.github import Pull
from scripts.pr_cleanup import cleanup
from tests.conftest import HEAD


@pytest.mark.parametrize("merged", [False, True])
def test_cleanup_keeps_merged_staging_but_retires_preview(make_submission, monkeypatch, merged):
    manifest, _ = make_submission()
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted by @Reader-One through PaperFlow.", "closed", merged, frozenset())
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
        expected.append(call("staging", staged))
    assert storage.delete_object.call_args_list == expected


def test_failure_cleanup_cannot_delete_a_new_head(make_submission, monkeypatch):
    manifest, _ = make_submission()
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted by @Reader-One through PaperFlow.", "open", False, frozenset())
    github, store = Mock(), Mock()
    github.pull.return_value = replace(pull, head="b" * 40)
    assert cleanup(github, store, 17, HEAD, failed=True, bucket="staging") == 0
    store.delete_object.assert_not_called()
