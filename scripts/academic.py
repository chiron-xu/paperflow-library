"""Live verification against arXiv and Crossref with explicit retry semantics."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import quote, urlsplit

import httpx
from bs4 import BeautifulSoup
from bs4.exceptions import ParserRejectedMarkup
from lxml import etree

from scripts.common import ARXIV_ID, Manifest, WireError, version_number
from scripts.retry import HTTP_BACKOFF, retry_after_seconds, wait_before_retry

USER_AGENT = "PaperFlow-Library/1.0 (+https://github.com/chiron-xu/paperflow-library)"
API_BACKOFF = (5, 15, 30, 45)
VERSION_DIGITS = r"([1-9][0-9]{0,8})"


class AcademicUnavailable(WireError):
    """An upstream outage or unusable response. The gate can be retried."""


@dataclass(frozen=True)
class AcademicIdentity:
    title_similarity: float
    author_similarity: float
    arxiv_version: int | None


@dataclass(frozen=True)
class Record:
    title: str
    authors: list[str]
    doi: str | None = None
    version: int | None = None


def fetch(
    http: httpx.Client, url: str, *, backoff: tuple[int, ...] = API_BACKOFF,
    source: str = "Academic API", **kwargs,
) -> httpx.Response:
    for attempt, delay in enumerate((*backoff, None), 1):
        retry_after = 0
        try:
            response = http.get(url, headers={"User-Agent": USER_AGENT}, follow_redirects=False, **kwargs)
        except httpx.RequestError:
            pass
        else:
            if response.status_code == 404:
                raise WireError("Academic identifier was not found")
            if response.status_code == 200:
                return response
            if response.status_code != 429 and response.status_code < 500:
                raise AcademicUnavailable(f"{source} returned HTTP {response.status_code}")
            retry_after = retry_after_seconds(response.headers.get("retry-after"))
        if delay is None or not wait_before_retry(delay, retry_after):
            attempts = "attempt" if attempt == 1 else "attempts"
            raise AcademicUnavailable(f"{source} unavailable after {attempt} {attempts}")


def normalize(text: str) -> str:
    text = re.sub(r"<[^<>]+>", " ", html.unescape(text))
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text))


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalize(left), normalize(right), autojunk=False).ratio()


def _strip_email(text: str) -> str:
    return re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " ", text)


def author_similarity(left: list[str], right: list[str], *, allow_prefix: bool = False) -> float:
    def name_score(first: str, second: str) -> float:
        first_clean, second_clean = _strip_email(first), _strip_email(second)
        a, b = normalize(first_clean).split(), normalize(second_clean).split()
        if not a or not b:
            return 0.0
        a_initials = "".join(word[0] for word in a[:-1])
        b_initials = "".join(word[0] for word in b[:-1])
        if (
            a[-1] == b[-1] and a_initials and b_initials
            and (a_initials.startswith(b_initials) or b_initials.startswith(a_initials))
        ):
            return 1.0
        return similarity(first_clean, second_clean)

    # Informational similarity only; author lists vary widely across PDF covers and arXiv metadata.
    pairs = list(zip(left, right))
    full_score = sum(name_score(a, b) for a, b in pairs) / max(len(left), len(right), 1)
    if allow_prefix and left and len(left) < len(right) and len(right) >= 10:
        prefix_score = sum(name_score(a, b) for a, b in pairs) / len(left)
        return max(full_score, prefix_score)
    return full_score


def _arxiv_api_record(http: httpx.Client, requested: str, identifier: str, version: int | None) -> Record:
    response = fetch(http, "https://export.arxiv.org/api/query", params={"id_list": requested})
    atom = "{http://www.w3.org/2005/Atom}"
    try:
        root = etree.fromstring(response.content, parser=etree.XMLParser(resolve_entities=False, no_network=True))
        if root.tag != atom + "feed" or root.getroottree().docinfo.doctype:
            raise ValueError
        entries = root.findall(atom + "entry")
        for entry in entries:
            entry_url = urlsplit(entry.findtext(atom + "id", ""))
            if entry_url.hostname not in {"arxiv.org", "export.arxiv.org"} or not entry_url.path.startswith("/abs/"):
                continue
            match = re.fullmatch(rf"(.+)v{VERSION_DIGITS}", entry_url.path[5:])
            if not match or match[1].lower() != identifier.lower() or (version is not None and int(match[2]) != version):
                continue
            title = entry.findtext(atom + "title", "").strip()
            authors = [person.findtext(atom + "name", "").strip() for person in entry.findall(atom + "author")]
            if not title or not authors or not all(authors):
                raise ValueError
            doi = entry.findtext("{http://arxiv.org/schemas/atom}doi", "").strip().lower()
            return Record(title, authors, doi or None, int(match[2]))
    except (ValueError, etree.XMLSyntaxError):
        raise AcademicUnavailable("arXiv returned unusable metadata") from None
    raise WireError("arXiv identifier or version was not found")


def _arxiv_html_record(http: httpx.Client, requested: str, identifier: str, version: int | None) -> Record:
    response = fetch(http, "https://arxiv.org/abs/" + quote(requested, safe="/"),
                     backoff=HTTP_BACKOFF, source="arXiv abstract page")
    try:
        page = BeautifulSoup(response.text, "lxml")
    except ParserRejectedMarkup:
        raise AcademicUnavailable("arXiv abstract page returned unusable metadata") from None
    head = page.head
    if head is None:
        raise AcademicUnavailable("arXiv abstract page returned unusable metadata")

    def citation(name: str) -> list[str]:
        return [tag.get("content", "").strip() for tag in head.find_all("meta", attrs={"name": f"citation_{name}"})]

    ids, titles, authors, dois = (citation(name) for name in ("arxiv_id", "title", "author", "doi"))
    if (
        [value.casefold() for value in ids] != [identifier.casefold()]
        or len(titles) != 1 or not titles[0] or not authors or not all(authors) or len(dois) > 1
    ):
        raise AcademicUnavailable("arXiv abstract page returned unusable metadata")
    for index, author in enumerate(authors):
        last, comma, first = author.partition(",")
        if comma and last.strip() and first.strip():
            authors[index] = f"{first.strip()} {last.strip()}"

    current_versions = set()
    if title := head.title:
        match = re.match(rf"\[({ARXIV_ID.pattern})(?:v{VERSION_DIGITS})?\]", title.get_text(strip=True), re.I)
        if match:
            if match[1].casefold() != identifier.casefold():
                raise AcademicUnavailable("arXiv abstract page returned inconsistent identifiers")
            if match[2]:
                current_versions.add(int(match[2]))
    history = page.select_one(".submission-history")
    if history:
        # arXiv links the other revisions and displays the current revision without a link.
        for marker in history.select("strong"):
            match = re.fullmatch(rf"\[v{VERSION_DIGITS}\]", marker.get_text(strip=True))
            if match and not (marker.find("a") or marker.find_parent("a")):
                current_versions.add(int(match[1]))
    dateline = page.select_one(".dateline")
    dateline_text = dateline.get_text(" ", strip=True) if dateline else ""
    if match := re.search(rf"\(this version, v{VERSION_DIGITS}\)", dateline_text):
        current_versions.add(int(match[1]))

    if version is None and history:
        latest = re.findall(rf"\[v{VERSION_DIGITS}\]", history.get_text(" "))
        if latest:
            current_versions.add(max(map(int, latest)))
    if len(current_versions) != 1 or (version is not None and version not in current_versions):
        raise AcademicUnavailable("arXiv abstract page did not verify the requested version")
    (resolved,) = current_versions
    return Record(titles[0], authors, (dois[0].lower() or None) if dois else None, resolved)


def arxiv_record(http: httpx.Client, identifier: str, version: int | None) -> Record:
    requested = f"{identifier}v{version}" if version is not None else identifier
    try:
        return _arxiv_api_record(http, requested, identifier, version)
    except AcademicUnavailable:
        return _arxiv_html_record(http, requested, identifier, version)


def crossref_record(http: httpx.Client, identifier: str) -> Record:
    response = fetch(http, "https://api.crossref.org/works/" + quote(identifier, safe="/"))
    try:
        item = response.json()["message"]
        if item["DOI"].lower() != identifier:
            raise ValueError
        title = item["title"][0]
        authors = [
            " ".join(value for value in (author.get("given"), author.get("family")) if value)
            or author.get("name", "")
            for author in item["author"]
        ]
        if not isinstance(title, str) or not title.strip() or not authors or not all(authors):
            raise ValueError
        return Record(title, authors)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        raise AcademicUnavailable("Crossref returned unusable metadata") from None


def verify_identity(http: httpx.Client, manifest: Manifest, version_hint: int | None = None) -> AcademicIdentity:
    records = []
    version = None
    doi_verified = False
    if manifest.arxiv_id:
        record = arxiv_record(http, manifest.arxiv_id, version_number(manifest.arxiv_version) or version_hint)
        records.append(record)
        version = record.version
        doi_verified = manifest.doi in {record.doi, f"10.48550/arxiv.{manifest.arxiv_id.lower()}"}
    if manifest.doi and not doi_verified:
        records.append(crossref_record(http, manifest.doi))
    title = min(similarity(manifest.title, record.title) for record in records)
    author = min(
        author_similarity(manifest.authors, record.authors, allow_prefix=title >= 0.95)
        for record in records
    )
    if title < 0.85:
        raise WireError("Academic title similarity is below 0.85")
    return AcademicIdentity(title, author, version)
