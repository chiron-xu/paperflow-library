import pytest

from scripts.bundle import Brief
from scripts.common import CatalogContributor, Manifest
from tests.conftest import ANON_STAGING, STAGING_UUID


def test_anonymous_manifest_round_trip(make_submission):
    _, root = make_submission(github_login=None, staging=ANON_STAGING)
    manifest = Manifest.read((root / "manifest.json").read_bytes())
    assert manifest.contributor.github_login is None
    assert manifest.staging_id == ANON_STAGING


@pytest.mark.parametrize(("github_login", "staging_id"), [
    ("alice", ANON_STAGING),
    (None, f"alice/{STAGING_UUID}"),
    ("Reader-One", f"other/{STAGING_UUID}"),
    (None, "_anon/12345678-1234-1321-8000-123456789abc"),
])
def test_manifest_rejects_invalid_staging_binding(make_submission, github_login, staging_id):
    manifest, _ = make_submission()
    data = manifest.model_dump()
    data["contributor"]["github_login"] = github_login
    data["staging_id"] = staging_id
    with pytest.raises(ValueError, match="Staging ID is invalid or belongs to a different contributor"):
        Manifest.model_validate(data)


@pytest.mark.parametrize("login", ["", "_anon", "reader--one", "a" * 40])
def test_non_null_github_login_remains_strict(login):
    with pytest.raises(ValueError, match="Invalid GitHub login"):
        CatalogContributor(github_login=login)


def test_brief_accepts_organization_reviewed_flag():
    brief = Brief.model_validate({"domain": "AI", "organization_reviewed": True})
    assert brief.organization_reviewed is True
