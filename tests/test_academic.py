import httpx
import pytest

from scripts.academic import AcademicUnavailable, verify_identity
from scripts.common import WireError
from tests.conftest import TITLE

ARXIV = "https://export.arxiv.org/api/query"
CROSSREF = "https://api.crossref.org/works/10.1234/test"


def atom(title=TITLE, version=10, authors=("Ava Green", "Bing Lin")):
    contributors = "".join(f"<author><name>{author}</name></author>" for author in authors)
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        f"<id>http://arxiv.org/abs/2501.12948v{version}</id><title>{title}</title>{contributors}</entry></feed>"
    )


def test_arxiv_resolves_missing_version(make_submission, respx_mock):
    manifest, _ = make_submission(version=None)
    route = respx_mock.get(ARXIV).respond(200, text=atom())
    with httpx.Client() as http:
        record = verify_identity(http, manifest)
    assert record.arxiv_version == 10
    assert record.title_similarity == record.author_similarity == 1
    assert route.calls.last.request.url.params["id_list"] == "2501.12948"


@pytest.mark.parametrize("status", [429, 503])
def test_transient_errors_retry_without_fraud_rejection(make_submission, respx_mock, monkeypatch, status):
    manifest, _ = make_submission()
    backoffs = []
    monkeypatch.setattr("scripts.academic.time.sleep", backoffs.append)
    route = respx_mock.get(ARXIV).respond(status)
    with httpx.Client() as http, pytest.raises(AcademicUnavailable):
        verify_identity(http, manifest)
    assert route.call_count == 3
    assert backoffs == [1, 2]


@pytest.mark.parametrize("status", [404, 200])
def test_missing_is_permanent(make_submission, respx_mock, status):
    manifest, _ = make_submission()
    route = respx_mock.get(ARXIV).respond(status, text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
    with httpx.Client() as http, pytest.raises(WireError) as exc:
        verify_identity(http, manifest)
    assert not isinstance(exc.value, AcademicUnavailable)
    assert route.call_count == 1


def test_dual_id_requires_matching_crossref_metadata(make_submission, respx_mock):
    manifest, _ = make_submission(version="v10", doi="10.1234/test")
    respx_mock.get(ARXIV).respond(200, text=atom())
    route = respx_mock.get(CROSSREF).respond(200, json={"message": {
        "title": ["An unrelated article about protein crystallography"], "DOI": "10.1234/test",
        "author": [{"given": "Ava", "family": "Green"}, {"given": "Bing", "family": "Lin"}],
    }})
    with httpx.Client() as http, pytest.raises(WireError, match="similarity"):
        verify_identity(http, manifest)
    assert route.called


def test_crossref_only_and_author_initials(make_submission, respx_mock):
    manifest, _ = make_submission(key="doi:10.1234/test")
    respx_mock.get(CROSSREF).respond(200, json={"message": {
        "title": [TITLE.upper()], "DOI": "10.1234/TEST",
        "author": [{"given": "A.", "family": "Green"}, {"given": "B.", "family": "Lin"}],
    }})
    with httpx.Client() as http:
        assert verify_identity(http, manifest).author_similarity == 1


def test_large_team_consortium_byline_accepted_on_exact_title(make_submission, respx_mock):
    manifest, _ = make_submission()
    manifest = manifest.model_copy(update={"authors": ["Qwen Team"]})
    many_authors = [f"Researcher {i}" for i in range(1, 25)]
    respx_mock.get(ARXIV).respond(200, text=atom(manifest.title, version=2, authors=many_authors))
    with httpx.Client() as http:
        result = verify_identity(http, manifest)
    assert result.title_similarity == 1
    assert result.author_similarity == 1


def test_consortium_byline_still_rejected_on_mismatched_title(make_submission, respx_mock):
    manifest, _ = make_submission()
    manifest = manifest.model_copy(update={"authors": ["Qwen Team"]})
    many_authors = [f"Researcher {i}" for i in range(1, 25)]
    respx_mock.get(ARXIV).respond(200, text=atom("Completely Different Title", version=2, authors=many_authors))
    with httpx.Client() as http, pytest.raises(WireError, match="similarity"):
        verify_identity(http, manifest)
