"""Wire models, identifiers, and repository readers shared by all commands."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Za-z]{2})?/\d{7})", re.ASCII)
DOI = re.compile(r'10\.\d{4,9}/[^\s<>"{}|\\^`]+')
SLUG = re.compile(r"[a-z0-9._-]+")
REVISION = re.compile(r"[0-9a-f]{12}")
LOGIN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
STAGING = re.compile(
    r"(?:_anon|[a-z0-9]+(?:-[a-z0-9]+)*)/[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
MANIFEST_PATH = re.compile(r"papers/[a-z0-9._-]+/manifest\.json")

PAPER_DOMAIN_LABELS = {
    "foundation": "基座与架构",
    "reasoning_rl": "推理与强化学习",
    "agent": "智能体",
    "multimodal": "多模态",
    "infra": "系统与基础设施",
    "eval": "评测与基准",
    "recsys": "搜广推",
    "frontier": "跨学科与前沿",
}
# Synced with PaperFlow backend/credentials.py.
SECRET_RE = re.compile(
    r"""\bbearer\s+[\w.~+/=-]+|\bsk-[\w-]{8,}|"""
    r"""\b(?:api[_ -]?key|token|secret|password|(?:proxy-)?authorization)\b["']?\s*[:=]\s*"""
    r"""(?:"[^"]*"|'[^']*'|(?:bearer\s+)?[^\s,;]+)""",
    re.IGNORECASE,
)
EXTRA_SECRET_RE = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]{12,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
# Prose scanning requires stronger evidence than log redaction. The sk- prefix
# also covers OpenAI project and Anthropic keys.
BUNDLE_CREDENTIAL_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,})"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_-]{35}(?![0-9A-Za-z_-])"
    r"|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|\b(?i:bearer)\s+[A-Za-z0-9._~+/=-]{20,}"
    r"""|\b(?i:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"""
    r"""private[_-]?key|aws_secret_access_key)\b["']?\s*[:=]\s*["']?[A-Za-z0-9._~+/=-]{16,}["']?"""
)

PUBLIC_BUCKET = "nowlab-paperflow"
STAGING_BUCKET = "nowlab-paperflow-staging"
MAX_FILE_BYTES = 150 * 1024 * 1024
MAX_BUNDLE_BYTES = 250 * 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024
CONTENT_TYPES = {
    ".json": "application/json", ".pdf": "application/pdf", ".svg": "image/svg+xml",
    ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
}
ASSET_PATH = re.compile(r"assets/[A-Za-z0-9_][A-Za-z0-9._-]{0,249}\.(?:svg|webp|png|jpe?g)")
ROOT_FILES = {"bundle.json", "origin.pdf", "dual.pdf"}

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{12}$")]
HeadSHA = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{40}$")]


class WireError(ValueError):
    """A safe-to-report wire error."""


class ConfigurationError(WireError):
    """An unavailable or invalid deployment setting."""


def slug_for(canonical_key: str) -> str:
    kind, _, identifier = canonical_key.partition(":")
    if kind == "arxiv" and ARXIV_ID.fullmatch(identifier):
        return "arxiv_" + identifier.lower().replace("/", "__")
    if kind == "doi" and DOI.fullmatch(identifier):
        return "doi_" + hashlib.sha256(identifier.lower().encode()).hexdigest()[:16]
    raise WireError("Invalid canonical key")


def version_number(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and re.fullmatch(r"v[1-9][0-9]{0,8}", value):
        return int(value[1:])
    if type(value) is int and 1 <= value <= 999_999_999:
        return value
    raise WireError("Invalid arXiv version")


def validate_version(value: str | int) -> str | int:
    version_number(value)
    return value


Version = Annotated[str | int, AfterValidator(validate_version)]


def asset_path(value: str) -> str:
    if len(value) > 255 or ".." in value or not ASSET_PATH.fullmatch(value):
        raise WireError("Invalid asset path")
    return value


AssetPath = Annotated[str, AfterValidator(asset_path)]


def file_type(path: str) -> str:
    if path not in ROOT_FILES:
        asset_path(path)
    return CONTENT_TYPES[Path(path).suffix]


def wire_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def parse_json(raw: bytes | str) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise WireError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(_: str) -> None:
        raise WireError("Non-finite JSON number")

    try:
        return json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        raise WireError("Invalid or ambiguous JSON") from None


class WireModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True, allow_inf_nan=False)

    @classmethod
    def read(cls, raw: bytes | str) -> Self:
        return cls.validate_wire(parse_json(raw))

    @classmethod
    def validate_wire(cls, value: object) -> Self:
        try:
            return cls.model_validate(value)
        except ValidationError as exc:
            raise WireError(f"Invalid {cls.__name__} schema ({exc.error_count()} validation errors)") from None


class CatalogContributor(WireModel):
    github_login: str | None = None

    @model_validator(mode="after")
    def check_login(self) -> Self:
        login = self.github_login
        if login is not None and (len(login) > 39 or not LOGIN.fullmatch(login)):
            raise WireError("Invalid GitHub login")
        return self


class Contributor(CatalogContributor):
    submitted_at: NonEmpty
    app_version: NonEmpty
    models_used: dict[str, str] | None = None


class FileInfo(WireModel):
    size: int = Field(gt=0, le=MAX_FILE_BYTES)
    sha256: Digest
    content_type: str


class ManifestFile(FileInfo):
    path: str

    @model_validator(mode="after")
    def check_path(self) -> Self:
        if self.content_type != file_type(self.path):
            raise WireError("File MIME type disagrees with its path")
        return self

    @property
    def mime(self) -> str:
        return file_type(self.path)


def revision_for(files: list[ManifestFile], bundle_without_revision: dict) -> str:
    """Use the producer's revision preimage and the explicit asset/PDF hashes.

    The exact bytes of the final bundle are verified independently against files[].
    Including their hash here would make the revision self-referential.
    """
    hashes = {entry.path: entry.sha256 for entry in files}
    preimage = {
        "bundle_sha256": hashlib.sha256(wire_json(bundle_without_revision)).hexdigest(),
        "origin_pdf_sha256": hashes.get("origin.pdf"),
        "dual_pdf_sha256": hashes.get("dual.pdf"),
        "assets": [{"path": path, "sha256": digest} for path, digest in sorted(hashes.items())
                   if path.startswith("assets/")],
    }
    return hashlib.sha256(wire_json(preimage)).hexdigest()[:12]


def check_files(files: list[ManifestFile]) -> None:
    paths = {file.path for file in files}
    if not 1 <= len(files) <= 300 or "bundle.json" not in paths or len(paths) != len(files):
        raise WireError("The file list must contain bundle.json and unique paths")
    if len({path.casefold() for path in paths}) != len(paths):
        raise WireError("File paths collide when compared case-insensitively")
    if sum(file.size for file in files) > MAX_BUNDLE_BYTES:
        raise WireError("Bundle exceeds 250 MB")


class PaperIdentity(WireModel):
    canonical_key: str
    arxiv_id: str | None = None
    arxiv_version: Version | None = None
    doi: str | None = None

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        slug_for(self.canonical_key)
        if self.arxiv_id is not None and not ARXIV_ID.fullmatch(self.arxiv_id):
            raise WireError("Invalid arXiv identifier")
        if self.doi is not None and (not DOI.fullmatch(self.doi) or self.doi != self.doi.lower()):
            raise WireError("DOI must be lowercase and valid")
        if self.arxiv_version is not None and self.arxiv_id is None:
            raise WireError("arXiv version requires an arXiv ID")
        kind, identifier = self.canonical_key.split(":", 1)
        if identifier != (self.arxiv_id if kind == "arxiv" else self.doi):
            raise WireError("Canonical key disagrees with its academic ID")
        return self


class PaperCard(PaperIdentity):
    title: NonEmpty
    title_zh: str | None = None
    authors: list[NonEmpty] = Field(min_length=1)
    year: int | None = Field(default=None, ge=1000, le=9999)
    venue: str | None = None
    tags: list[str] = Field(default_factory=list)
    one_line_summary: str | None = None
    primary_org: str | None = None
    org_domain: str | None = None
    icon_rel_path: AssetPath | None = None
    icon_kind: Literal["emblem", "org"] | None = None
    cover_rel_path: AssetPath | None = None
    ai_rating: float | None = None
    citation_count: int | None = Field(default=None, ge=0)


class Manifest(PaperCard):
    schema_version: Literal[1]
    slug: str
    revision: Revision
    contributor: Contributor
    staging_id: str | None = None
    translatable_blocks: int | None = Field(default=None, ge=0)
    files: list[ManifestFile] = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def check_manifest(self) -> Self:
        if self.slug != slug_for(self.canonical_key):
            raise WireError("Slug disagrees with the canonical key")
        if self.staging_id is not None:
            login = self.contributor.github_login
            owner = "_anon" if login is None else login.lower()
            if not STAGING.fullmatch(self.staging_id) or self.staging_id.split("/", 1)[0] != owner:
                raise WireError("Staging ID is invalid or belongs to a different contributor")
        check_files(self.files)
        return self

    @property
    def prefix(self) -> str:
        return f"{self.slug}/{self.revision}"


class CatalogPaper(PaperCard):
    slug: str
    revision: Revision
    published_prefix: str
    contributor: CatalogContributor
    has_origin_pdf: bool
    has_dual_pdf: bool

    @model_validator(mode="after")
    def check_prefix(self) -> Self:
        if self.slug != slug_for(self.canonical_key) or self.published_prefix != f"{self.slug}/{self.revision}":
            raise WireError("Invalid catalog prefix")
        return self


class Catalog(WireModel):
    schema_version: Literal[1] = 1
    papers: list[CatalogPaper]


class PreviewIndex(WireModel):
    head_sha: HeadSHA
    staging_id: str
    slug: str
    files: dict[str, FileInfo]

    @model_validator(mode="after")
    def check_index(self) -> Self:
        if not STAGING.fullmatch(self.staging_id) or not SLUG.fullmatch(self.slug):
            raise WireError("Invalid preview index scope")
        check_files([ManifestFile(path=path, **file.model_dump()) for path, file in self.files.items()])
        return self

    @classmethod
    def for_manifest(cls, manifest: Manifest, head_sha: str) -> Self:
        if manifest.staging_id is None:
            raise WireError("Preview requires a bound staging ID")
        return cls(
            head_sha=head_sha,
            staging_id=manifest.staging_id,
            slug=manifest.slug,
            files={file.path: FileInfo(size=file.size, sha256=file.sha256, content_type=file.mime)
                   for file in manifest.files},
        )


def sign_preview_token(pr_number: int, exp_unix: int, secret: str) -> str:
    if pr_number < 1 or exp_unix < 1 or not secret:
        raise WireError("Invalid preview token parameters")
    message = f"pr:{pr_number}:{exp_unix}".encode()
    digest = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    return f"{exp_unix}.{digest}"


def verify_preview_token(pr_number: int, token: str, secret: str, *, now: int | None = None) -> bool:
    match = re.fullmatch(r"([0-9]{1,15})\.([a-f0-9]{64})", token)
    if not match or pr_number < 1 or not secret:
        return False
    if int(match[1]) < (int(time.time()) if now is None else now):
        return False
    expected = hmac.digest(secret.encode(), f"pr:{pr_number}:{match[1]}".encode(), "sha256").hex()
    return hmac.compare_digest(match[2], expected)


def read_limited(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        raw = file.read(limit + 1)
    if len(raw) > limit:
        raise WireError("Local file exceeds its size limit")
    return raw


def load_manifests(repo: Path) -> list[Manifest]:
    result = []
    papers = repo / "papers"
    if papers.is_symlink():
        raise WireError("The papers directory must be a real directory")
    for path in sorted(papers.glob("*/manifest.json")):
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise WireError("Manifest paths must be regular files")
        manifest = Manifest.read(read_limited(path, MAX_MANIFEST_BYTES))
        if path.parent.name != manifest.slug:
            raise WireError("Manifest directory disagrees with its slug")
        if any(identity_matches(manifest, existing) for existing in result):
            raise WireError("Duplicate academic identity on main")
        result.append(manifest)
    return result


def identity_matches(left: Manifest, right: Manifest) -> bool:
    return (
        left.slug == right.slug
        or bool(left.arxiv_id and right.arxiv_id and left.arxiv_id.lower() == right.arxiv_id.lower())
        or bool(left.doi and left.doi == right.doi)
    )


def required_env(name: str) -> str:
    if value := os.environ.get(name, "").strip():
        return value
    raise ConfigurationError(f"Missing {name}")
