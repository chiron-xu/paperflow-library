"""Live verification against arXiv and Crossref with explicit retry semantics."""

from __future__ import annotations

import html
import re
import time
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from urllib.parse import quote, urlsplit

import httpx
from lxml import etree

from scripts.common import Manifest, WireError, version_number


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


def fetch(http: httpx.Client, url: str, **kwargs) -> httpx.Response:
    for attempt in range(3):
        try:
            response = http.get(url, follow_redirects=False, **kwargs)
        except httpx.RequestError:
            response = None
        if response is not None:
            if response.status_code == 404:
                raise WireError("Academic identifier was not found")
            if response.status_code == 200:
                return response
            if response.status_code != 429 and response.status_code < 500:
                raise AcademicUnavailable(f"Academic API returned HTTP {response.status_code}")
        if attempt < 2:
            time.sleep(2 ** attempt)
    raise AcademicUnavailable("Academic API unavailable after three attempts")


def normalize(text: str) -> str:
    text = re.sub(r"<[^<>]+>", " ", html.unescape(text))
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", text))


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalize(left), normalize(right), autojunk=False).ratio()


def _strip_email(text: str) -> str:
    return re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " ", text)


_CONSORTIUM_RE = re.compile(
    r"\b(?:team|group|lab|labs|ai|research|consortium|collaboration|collective|contributors|authors|community)\b",
    re.IGNORECASE,
)


def _is_consortium_byline(authors: list[str]) -> bool:
    return 1 <= len(authors) <= 3 and any(_CONSORTIUM_RE.search(name) for name in authors)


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

    # An author list in the canonical metadata has a defined order.
    pairs = list(zip(left, right))
    full_score = sum(name_score(a, b) for a, b in pairs) / max(len(left), len(right), 1)
    # Consortium / large-team technical reports often show only the lead team or first N authors
    # on the PDF cover while arXiv lists dozens or hundreds of individual contributors.
    if allow_prefix and left and len(left) < len(right) and len(right) >= 10:
        if _is_consortium_byline(left):
            return 1.0
        prefix_score = sum(name_score(a, b) for a, b in pairs) / len(left)
        return max(full_score, prefix_score)
    return full_score


def arxiv_record(http: httpx.Client, identifier: str, version: int | None) -> Record:
    requested = f"{identifier}v{version}" if version else identifier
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
            match = re.fullmatch(r"(.+)v([1-9][0-9]{0,8})", entry_url.path[5:])
            if not match or match[1].lower() != identifier.lower() or (version and int(match[2]) != version):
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
    if title < 0.85 or author < 0.85:
        raise WireError("Academic title or author similarity is below 0.85")
    return AcademicIdentity(title, author, version)
