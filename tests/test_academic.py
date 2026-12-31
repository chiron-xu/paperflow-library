import httpx
import pytest

from scripts.academic import AcademicUnavailable, arxiv_record, fetch, verify_identity
from scripts.common import WireError
from tests.conftest import TITLE

ARXIV = "https://export.arxiv.org/api/query"
ABS = "https://arxiv.org/abs/2501.12948"
CROSSREF = "https://api.crossref.org/works/10.1234/test"
USER_AGENT = "PaperFlow-Library/1.0 (+https://github.com/chiron-xu/paperflow-library)"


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
    assert route.calls.last.request.headers["user-agent"] == USER_AGENT


@pytest.mark.parametrize("status", [429, 503])
def test_academic_api_exhaustion_reports_five_attempts(respx_mock, retry_sleeps, status):
    route = respx_mock.get(ARXIV).mock(side_effect=[
        httpx.Response(status, headers={"Retry-After": "10"}),
        httpx.ReadTimeout("temporary"),
        httpx.Response(status),
        httpx.Response(status, headers={"Retry-After": "3600"}),
        httpx.Response(status),
    ])
    with httpx.Client() as http, pytest.raises(AcademicUnavailable, match="after 5 attempts"):
        fetch(http, ARXIV)
    assert route.call_count == 5
    assert retry_sleeps == [10, 15, 30, 60]


@pytest.mark.parametrize(("status", "body"), [
    (404, ""), (200, '<feed xmlns="http://www.w3.org/2005/Atom"/>'), (200, atom(version=1)),
])
def test_api_missing_entry_or_version_is_permanent(make_submission, respx_mock, retry_sleeps, status, body):
    manifest, _ = make_submission()
    route = respx_mock.get(ARXIV).respond(status, text=body)
    fallback = respx_mock.get(ABS + "v2").respond(200)
    with httpx.Client() as http, pytest.raises(WireError) as exc:
        verify_identity(http, manifest)
    assert not isinstance(exc.value, AcademicUnavailable)
    assert route.call_count == 1 and not fallback.called and retry_sleeps == []


def test_academic_stops_at_retry_deadline(respx_mock, monkeypatch, retry_sleeps):
    monkeypatch.setattr("scripts.retry._deadline", 100)
    monkeypatch.setattr("scripts.retry.monotonic", lambda: 98)
    route = respx_mock.get(ARXIV).respond(503)
    with httpx.Client() as http, pytest.raises(AcademicUnavailable, match="after 1 attempt$"):
        fetch(http, ARXIV)
    assert route.call_count == 1 and retry_sleeps == []


def abs_page(*, identifier="2501.12948", title_prefix="2501.12948v2", evidence="", authors=True):
    author_tags = (
        '<meta name="citation_author" content="Green, Ava"><meta name="citation_author" content="Lin, Bing">'
        if authors else ""
    )
    return f"""<!doctype html>
    <html><head><title>[{title_prefix}] {TITLE}</title>
    <meta name="citation_arxiv_id" content="{identifier}">
    <meta name="citation_title" content="{TITLE}">{author_tags}
    <meta name="citation_doi" content="10.1234/TEST">
    </head><body>{evidence}</body></html>"""


@pytest.mark.parametrize(("version", "prefix", "history", "resolved"), [
    ("v2", "2501.12948v2", '<strong>[v2]</strong><strong><a href="/abs/2501.12948v10">[v10]</a></strong>', 2),
    ("v2", "2501.12948", '<strong>[v2]</strong><strong><a href="/abs/2501.12948v10">[v10]</a></strong>', 2),
    (None, "2501.12948", '<strong><a href="/abs/2501.12948v2">[v2]</a></strong><strong>[v10]</strong>', 10),
    (None, "2501.12948", "[v10] ... [v2]", 10),
])
def test_arxiv_uses_html_fallback_on_api_outage(
    make_submission, respx_mock, retry_sleeps, version, prefix, history, resolved,
):
    manifest, _ = make_submission(version=version, doi="10.1234/test")
    api = respx_mock.get(ARXIV).respond(503)
    page = abs_page(title_prefix=prefix, evidence=f'<div class="submission-history">{history}</div>')
    fallback = respx_mock.get(ABS + (version or "")).mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "12"}),
        httpx.Response(200, text=page),
    ])
    with httpx.Client() as http:
        record = verify_identity(http, manifest)
    assert record.arxiv_version == resolved
    assert record.title_similarity == record.author_similarity == 1
    assert api.call_count == 5
    assert fallback.call_count == 2 and fallback.calls.last.request.headers["user-agent"] == USER_AGENT
    assert retry_sleeps == [5, 15, 30, 45, 12]


def test_arxiv_html_dateline_and_case_insensitive_identifier(respx_mock):
    identifier = "math.AG/0601001"
    page = abs_page(identifier=identifier.lower(), title_prefix=identifier,
                    evidence='<div class="dateline">[Submitted on 1 Jan 2006 (this version, v4)]</div>')
    respx_mock.get(ARXIV).respond(200, text="<html>Cloudflare challenge</html>")
    respx_mock.get(f"https://arxiv.org/abs/{identifier}").respond(200, text=page)
    with httpx.Client() as http:
        assert arxiv_record(http, identifier, None).version == 4


@pytest.mark.parametrize("page", [
    "<html>Cloudflare challenge</html>",
    abs_page(identifier="2501.99999"),
    abs_page(title_prefix="2501.99999v2", evidence='<div class="submission-history"><strong>[v2]</strong></div>'),
    abs_page(authors=False),
    abs_page().replace("</head>", '<meta name="citation_doi" content="10.1234/OTHER"></head>'),
    abs_page().replace("<html><head>", "<html><head></head><body>").replace("</head><body></body>", "</body>"),
    abs_page().replace(f"<title>[2501.12948v2] {TITLE}</title>", "").replace(
        "<body>", f"<body><title>[2501.12948v2] {TITLE}</title>",
    ),
    abs_page(title_prefix="2501.12948v1"),
    abs_page(title_prefix="2501.12948", evidence='<div class="submission-history"><a>[v2]</a></div>'),
    abs_page(evidence='<div class="submission-history"><strong>[v3]</strong></div>'),
])
def test_arxiv_html_requires_identity_and_current_version(respx_mock, retry_sleeps, page):
    respx_mock.get(ARXIV).respond(403)
    route = respx_mock.get(ABS + "v2").respond(200, text=page)
    with httpx.Client() as http, pytest.raises(AcademicUnavailable, match="arXiv abstract page"):
        arxiv_record(http, "2501.12948", 2)
    assert route.call_count == 1 and retry_sleeps == []


def test_arxiv_unversioned_page_rejects_plain_dateline_revision(respx_mock):
    respx_mock.get(ARXIV).respond(403)
    respx_mock.get(ABS).respond(200, text=abs_page(
        title_prefix="2501.12948", evidence='<div class="dateline">[Submitted on 1 Jan 2025 (v1)]</div>',
    ))
    with httpx.Client() as http, pytest.raises(AcademicUnavailable, match="did not verify"):
        arxiv_record(http, "2501.12948", None)


@pytest.mark.parametrize(("status", "attempts", "delays"), [(404, 1, []), (503, 4, [5, 15, 30])])
def test_arxiv_html_404_is_permanent_and_outages_retry(respx_mock, retry_sleeps, status, attempts, delays):
    respx_mock.get(ARXIV).respond(403)
    route = respx_mock.get(ABS + "v99").respond(status)
    with httpx.Client() as http, pytest.raises(WireError) as exc:
        arxiv_record(http, "2501.12948", 99)
    assert isinstance(exc.value, AcademicUnavailable) == (status == 503)
    assert route.call_count == attempts and retry_sleeps == delays


def test_arxiv_html_never_follows_redirects(respx_mock):
    respx_mock.get(ARXIV).respond(403)
    respx_mock.get(ABS + "v2").respond(302, headers={"Location": ABS})
    route = respx_mock.get(ABS).respond(200, text=abs_page())
    with httpx.Client(follow_redirects=True) as http, pytest.raises(AcademicUnavailable, match="HTTP 302"):
        arxiv_record(http, "2501.12948", 2)
    assert not route.called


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
    route = respx_mock.get(CROSSREF).respond(200, json={"message": {
        "title": [TITLE.upper()], "DOI": "10.1234/TEST",
        "author": [{"given": "A.", "family": "Green"}, {"given": "B.", "family": "Lin"}],
    }})
    with httpx.Client() as http:
        assert verify_identity(http, manifest).author_similarity == 1
    assert route.calls.last.request.headers["user-agent"] == USER_AGENT


def test_author_mismatch_does_not_block_verified_title(make_submission, respx_mock):
    manifest, _ = make_submission()
    manifest = manifest.model_copy(update={"authors": ["Qwen Team"]})
    many_authors = [f"Researcher {i}" for i in range(1, 25)]
    respx_mock.get(ARXIV).respond(200, text=atom(manifest.title, version=2, authors=many_authors))
    with httpx.Client() as http:
        result = verify_identity(http, manifest)
    assert result.title_similarity == 1
    assert result.author_similarity < 0.85


def test_mismatched_title_still_rejected(make_submission, respx_mock):
    manifest, _ = make_submission()
    manifest = manifest.model_copy(update={"authors": ["Qwen Team"]})
    many_authors = [f"Researcher {i}" for i in range(1, 25)]
    respx_mock.get(ARXIV).respond(200, text=atom("Completely Different Title", version=2, authors=many_authors))
    with httpx.Client() as http, pytest.raises(WireError, match="title similarity"):
        verify_identity(http, manifest)
