"""Portable PaperFlow schema and deterministic privacy, DOM and quality checks."""

from __future__ import annotations

import html
import re
import unicodedata
import warnings
from collections.abc import Iterator
from typing import Literal
from urllib.parse import unquote, urlsplit

import tinycss2
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, XMLParsedAsHTMLWarning
from lxml import etree
from markdown_it import MarkdownIt
from pydantic import Field

from scripts.common import (
    BUNDLE_CREDENTIAL_RE,
    PAPER_DOMAIN_LABELS,
    Contributor,
    Manifest,
    NonEmpty,
    PaperCard,
    Revision,
    Version,
    WireError,
    WireModel,
    version_number,
)

RenderMode = Literal["html", "pdf_babeldoc", "pdf_origin"]
BlockKind = Literal["title", "abstract", "heading", "paragraph", "caption", "footnote", "list_item",
                    "theorem", "blockquote", "passthrough"]


class Placeholder(WireModel):
    id: NonEmpty
    kind: Literal["math", "cite", "link", "code", "inline_html"]
    raw_html: str
    summary: str = ""
    latex: str | None = None


class Block(WireModel):
    block_id: NonEmpty
    order_index: int = Field(ge=0)
    section_id: str | None = None
    section_title: str = ""
    section_level: int = 0
    kind: BlockKind = "paragraph"
    translatable: bool
    span_full_width: bool = False
    dom_tag: str = "p"
    dom_attrs: dict[str, str] = Field(default_factory=dict)
    en_html: str
    en_text: str
    en_plain: str = ""
    placeholders: list[Placeholder] = Field(default_factory=list)
    draft_zh: str | None = None
    draft_zh_html: str | None = None
    polished_zh: str | None = None
    polished_zh_html: str | None = None
    active_zh_version: Literal["draft", "polished"] = "draft"
    status: Literal["pending", "translating", "draft", "polishing", "polished", "failed", "skipped"] = "pending"
    qa_flags: list[str] = Field(default_factory=list)
    retry_count: int = 0
    version: int = 1
    updated_at: str = ""

    def active_translation(self) -> str:
        if self.active_zh_version == "polished":
            return self.polished_zh_html or self.draft_zh_html or ""
        return self.draft_zh_html or ""


class BriefTerm(WireModel):
    source: str
    target: str = ""
    keep_english: bool = True
    note: str = ""


class Brief(WireModel):
    domain: str = "General"
    one_line_summary_zh: str = ""
    summary_zh: str = ""
    style_notes: list[str] = Field(default_factory=list)
    terms: list[BriefTerm] = Field(default_factory=list)
    tex_macros: dict[str, str] = Field(default_factory=dict)
    suggested_tags: list[str] = Field(default_factory=list)
    suggested_questions: list[str] = Field(default_factory=list)
    organization_reviewed: bool = False


class Overview(WireModel):
    one_line_summary: str = ""
    problem_statement: str = ""
    core_method: str = ""
    key_contributions: list[str] = Field(default_factory=list)
    key_results: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)


class InsightLocation(WireModel):
    block_id: str | None = None
    section_id: str | None = None


class InsightAnchor(InsightLocation):
    label: str


class AblationItem(InsightLocation):
    component: str
    value: float | None = None
    delta: float | None = None
    delta_label: str = ""
    role: Literal["core_driver", "marginal", "regression"] = "core_driver"
    label: str = ""


class InsightVisual(WireModel):
    mode: Literal["ablation_chart", "mechanism_diagram", "none"] = "none"
    title: str = ""
    caption: str = ""
    metric_name: str = ""
    unit: str = ""
    higher_is_better: bool = True
    baseline_label: str = ""
    baseline_value: float | None = None
    ablation_data: list[AblationItem] = Field(default_factory=list)
    diagram_brief: str = ""


class InsightPointer(InsightAnchor):
    why: str = ""


class InsightVerdict(WireModel):
    headline: str = ""
    change: str = ""
    result: str = ""
    cost: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)


class InsightPoint(WireModel):
    id: str = ""
    title: str = ""
    body_md: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)


class InsightReality(WireModel):
    id: str = ""
    kind: Literal["strength", "caveat"] = "caveat"
    point: str = ""
    detail: str = ""
    verify: str = ""
    anchors: list[InsightAnchor] = Field(default_factory=list)


class InsightAction(WireModel):
    takeaway: str = ""
    must_read: list[InsightPointer] = Field(default_factory=list)


class Insight(WireModel):
    schema_version: Literal[3] = 3
    verdict: InsightVerdict = Field(default_factory=InsightVerdict)
    visual: InsightVisual = Field(default_factory=InsightVisual)
    insights: list[InsightPoint] = Field(default_factory=list)
    reality_check: list[InsightReality] = Field(default_factory=list)
    action: InsightAction = Field(default_factory=InsightAction)


class FrontAuthor(WireModel):
    name: str
    affil_ids: list[str] = Field(default_factory=list)
    marks: list[str] = Field(default_factory=list)


class FrontAffiliation(WireModel):
    id: str = ""
    name: str


class FrontLink(WireModel):
    kind: Literal["github", "huggingface", "modelscope", "project", "dataset", "demo", "email", "other"]
    label: str
    url: str


class FrontMatter(WireModel):
    subtitle: str = ""
    authors: list[FrontAuthor] = Field(default_factory=list)
    affiliations: list[FrontAffiliation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    links: list[FrontLink] = Field(default_factory=list)
    date: str = ""
    keywords: list[str] = Field(default_factory=list)


class TocItem(WireModel):
    section_id: str
    title_en: str
    title_zh: str | None = None
    level: int = 1
    first_block_id: str | None = None
    translated_count: int = 0
    total_count: int = 0


class Paper(PaperCard):
    abstract_en: str
    abstract_zh: str | None = None
    ai_rating_reason: str | None = None
    source_url: str | None = None
    original_url: str | None = None
    source_kind: Literal["arxiv_html", "ar5iv_html", "html_direct", "pdf_only", "local_pdf"] | None = None
    pipeline_state: Literal["completed", "partial"]
    active_mode: RenderMode = "html"
    available_modes: list[RenderMode] = Field(default_factory=list)
    has_origin_pdf: bool = False
    has_dual_pdf: bool = False
    total_blocks: int = Field(default=0, ge=0)
    translated_blocks: int = Field(default=0, ge=0)
    polished_blocks: int = Field(default=0, ge=0)
    failed_blocks: int = Field(default=0, ge=0)
    polish_ready: bool = False
    polish_applied: bool = False
    brief: Brief | None = None
    suggested_questions: list[str] = Field(default_factory=list)
    overview: Overview | None = None
    blog_md: str | None = None
    insight: Insight | None = None
    front_matter: FrontMatter | None = None
    toc: list[TocItem] = Field(default_factory=list)
    bibtex: str | None = None
    created_at: str = ""
    updated_at: str = ""


class DiagramNode(WireModel):
    id: str
    label: str
    detail: str
    block_id: str | None = None
    section_title: str | None = None


class Diagram(WireModel):
    title: str = ""
    summary: str = ""
    mermaid_code: str = ""
    visual_kind: Literal["interactive_html", "mermaid"] = "mermaid"
    visual_html: str = ""
    nodes: list[DiagramNode] = Field(default_factory=list)
    generated_at: str = ""
    updated_at: str = ""
    model_used: str = ""


class FocusItem(WireModel):
    block_id: str
    category: Literal["core_innovation", "key_method", "key_result", "limitation"]
    reason: str


class FocusMap(WireModel):
    items: list[FocusItem] = Field(default_factory=list)
    total_translatable: int = 0
    generated_at: str = ""
    model_used: str = ""


class LayoutCallout(WireModel):
    block_id: str
    style: Literal["key_takeaway", "contribution", "finding", "note"] = "key_takeaway"
    badge: str = "核心结论"


class LayoutGroup(WireModel):
    block_ids: list[str]
    kind: Literal["key_points", "steps", "comparison", "secondary_detail"]
    title: str = ""


class LayoutNote(WireModel):
    block_id: str
    label: str


class LayoutHints(WireModel):
    layout_version: int = 1
    masthead_style: Literal["centered_academic", "editorial_left"] = "centered_academic"
    has_title_rules: bool = True
    column_count: int = 1
    body_font_family: Literal["serif", "sans"] = "serif"
    block_roles: dict[str, str] = Field(default_factory=dict)
    callouts: list[LayoutCallout] = Field(default_factory=list)
    compact_block_ids: list[str] = Field(default_factory=list)
    groups: list[LayoutGroup] = Field(default_factory=list)
    margin_notes: list[LayoutNote] = Field(default_factory=list)
    summary_notes: str = ""
    llm_enriched: bool = False
    model_used: str = ""
    generated_at: str = ""


class Bundle(WireModel):
    schema_version: Literal[1]
    canonical_key: str
    slug: str
    revision: Revision
    arxiv_version: Version | None
    exported_at: NonEmpty
    contributor: Contributor
    paper: Paper
    blocks: list[Block] = Field(min_length=1, max_length=50_000)
    diagram: Diagram | None = None
    focus_map: FocusMap | None = None
    layout_hints: LayoutHints | None = None


PRIVATE_KEYS = frozenset("""
    annotations chat_threads chat_messages api_key user_rating starred reading_progress reading_status
    input_raw quality_report tex_source_path scoped_css_path last_scroll_anchor last_opened_at
    collection_ids error_message paper_id
""".split())
WINDOWS_SEGMENT = r"(?:[^\W_]|[.-])+(?:[ \t]+(?:[^\W_]|[.-])+)*"
LOCAL_PATH = re.compile(
    r"(?<![\w/])/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|(?<![\w\\])[A-Za-z]:[\\/](?:"
    r"(?i:Users|Windows|Program[ \t]*Files(?:[ \t]*\(x86\))?|ProgramData|Temp|"
    r"Documents|Desktop|Downloads|home|work|projects?|data)[\\/]"
    rf"""|{WINDOWS_SEGMENT}(?:[\\/]{WINDOWS_SEGMENT})+[\\/]?(?![ \t]*[{{}}$^_])(?=$|[\s<>"'`),;\]])"""
    r")|(?i:file://)"
)
HTTP_URL = re.compile(r"""\bhttps?://(?=[\w\[])[^\s<>"`\\]+""", re.IGNORECASE)
MARKUP = re.compile(r"<(?:[a-z][a-z0-9:_-]*(?=[\s/>])|[?!])", re.IGNORECASE)
MARKDOWN = MarkdownIt("commonmark", {"html": True})
WEB_URL = re.compile(r"""(?:https?:)?//[a-z0-9-][^\s<>"'`\\\]\[{}，。；]+""", re.IGNORECASE)
SPAM_HOSTS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "rebrand.ly", "cutt.ly", "is.gd",
    "doubleclick.net", "googlesyndication.com", "adservice.google.com",
})
SPAM_QUERY = re.compile(r"(?:^|&)(?:gclid|fbclid|msclkid|utm_[a-z_]+)=", re.IGNORECASE)
INJECTION_HINT = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above) instructions|system prompt|"
    r"act as (?:the|a) (?:reviewer|system)|untrusted_paper_content|"
    r"忽略.{0,10}(?:指令|提示词)|立即购买|点击领取",
    re.IGNORECASE,
)

HTML_TAGS = frozenset("""
    html head body meta title style article section main header footer aside nav div p span
    h1 h2 h3 h4 h5 h6 em strong b i u s strike del ins small big sub sup abbr cite dfn q
    blockquote pre code kbd samp var tt mark bdi bdo br wbr hr ul ol li dl dt dd figure
    figcaption img a table caption thead tbody tfoot colgroup col tr th td details summary
    time address label button ph annotation
""".split())
SVG_TAGS = frozenset("""
    svg g defs symbol use image path rect circle ellipse line polyline polygon text tspan
    textpath switch marker mask clippath pattern lineargradient radialgradient stop filter
    feblend fecolormatrix fecomponenttransfer fecomposite feconvolvematrix fediffuselighting
    fedisplacementmap fedistantlight fedropshadow feflood fefunca fefuncb fefuncg fefuncr
    fegaussianblur femerge femergenode femorphology feoffset fepointlight fespecularlighting
    fespotlight fetile feturbulence title desc metadata style
""".split())
MATH_TAGS = frozenset("""
    math semantics mrow mi mn mo mtext mspace ms mfrac msqrt mroot mstyle merror mpadded
    mphantom mfenced menclose msub msup msubsup munder mover munderover mmultiscripts
    mprescripts none mtable mtr mtd mlabeledtr annotation
""".split())
DOM_TAGS = HTML_TAGS | SVG_TAGS | MATH_TAGS
ACTIVE_TAGS = frozenset("""
    script iframe foreignobject frame frameset link base object embed portal applet form
    input template noscript annotation-xml animate animatetransform animatemotion set feimage
    audio video source track
""".split())
NON_PROSE_KINDS = {"title", "heading", "passthrough"}
SUBSTANTIAL_PROSE_KINDS = {"paragraph", "abstract", "theorem"}
WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*")
ROSTER_HEADING = re.compile(
    r"\b(?:authors?|contributors?|contributions?|acknowledg(?:e)?ments?|credits?|team)(?![a-z])"
    r"|(?:作者|贡献者?|致谢|团队)",
    re.IGNORECASE,
)
ROSTER_SEPARATOR = re.compile(r"[\n,，、;；·]+")
ROSTER_PUNCT = re.compile(r"[’'-]+")
ROSTER_LABEL = re.compile(r"^[^:：]{1,72}[:：]\s*|^[^.]{2,72}\.\s+(?=[A-Z][a-z])")
ROSTER_ROLE_LINE = re.compile(
    r"^(?:core\s+)?(?:contributors?|authors?|support(?:\s+staff)?|sponsors?|"
    r"(?:technical\s+)?advisors?|leads?|leadership|team|acknowledg(?:e)?ments?|credits?)"
    r"(?:\s*\([^)]{1,40}\))?\s*$",
    re.IGNORECASE,
)
ROSTER_CJK_PREFIX = re.compile(r"^[\u3400-\u9fff（）()\s]{2,24}(?=[A-Z][A-Za-z])")
ROSTER_NAME_PARTICLES = frozenset({
    "al", "ben", "bin", "da", "de", "del", "della", "den", "der", "di", "du", "e",
    "el", "ibn", "la", "le", "mac", "mc", "st", "ter", "van", "von", "y",
})
CODE_DECLARATION = re.compile(
    r"\b(?:package\s+[A-Za-z_]\w*|import\s*(?:\(|\"|[\w.]+)|"
    r"func\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\(|"
    r"type\s+[A-Za-z_]\w*\s+struct\s*\{|"
    r"def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[:({]|"
    r"return\s+[\w&*({\[\"']|#include\s*<)",
)
CODE_SYNTAX_CHARS = re.compile(r"[{}()\[\];:=<>]")
LATEX_ENV = re.compile(r"\\(?:begin|end)\s*\{[^}]*\}")
LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
LATEX_MATH_SYNTAX = re.compile(r"[\\{}_^$=]")
LATEX_UNIT = re.compile(r"\b\d+(?:\.\d+)?(?:cm|mm|pt|em|ex|in|px)\b", re.IGNORECASE)
LATEX_MATH_FUNCS = frozenset({
    "sin", "cos", "tan", "log", "exp", "min", "max", "arg", "lim", "sup", "inf", "det", "dim", "mod",
})
FORBIDDEN_ATTRS = frozenset("""
    action formaction srcdoc ping manifest background poster data codebase archive profile
    http-equiv contenteditable autofocus attributionsrc sizes xml:base base longdesc
""".split())
CSS_URL_ATTRS = frozenset("""
    fill stroke filter mask clip-path marker marker-start marker-mid marker-end cursor
    color-profile
""".split())


def audit_privacy(text: str) -> None:
    if "\x00" in text or re.search(r"[\ud800-\udfff]", text):
        raise WireError("Bundle contains invalid text")
    decoded = unicodedata.normalize("NFKC", html.unescape(unquote(text)))
    if BUNDLE_CREDENTIAL_RE.search(decoded):
        raise WireError("Bundle contains a credential pattern")
    if LOCAL_PATH.search(decoded):
        # Mask URLs before decoding percent escapes such as %20 inside their paths.
        outside_urls = HTTP_URL.sub(" ", unicodedata.normalize("NFKC", html.unescape(text)))
        decoded_outside_urls = unicodedata.normalize("NFKC", html.unescape(unquote(outside_urls)))
        if LOCAL_PATH.search(HTTP_URL.sub(" ", decoded_outside_urls)):
            raise WireError("Bundle contains a local path")


def strings(value: object) -> Iterator[str]:
    """Visit every string and dictionary key, including dynamic mapping keys."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if key.strip().lower() in PRIVATE_KEYS or key.strip().lower().endswith("_pdf_path"):
                    raise WireError("Bundle contains a forbidden private field")
                yield key
                pending.append(child)
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            yield item


def audit_link(value: str) -> None:
    try:
        url = urlsplit(value)
        hostname = (url.hostname or "").lower().rstrip(".")
    except ValueError:
        raise WireError("Invalid URL") from None
    if value.startswith(("#", "./#")) or not value:
        return
    if (url.scheme == "mailto" and url.path and not url.netloc and not url.query
            and re.fullmatch(r"[^\s@]+@[^\s@]+", url.path)):
        return
    if (url.scheme not in {"http", "https"} or not hostname or url.username or url.password
            or "\\" in value or any(ord(c) < 32 for c in value)):
        raise WireError("Unsafe link URL")
    if any(hostname == host or hostname.endswith("." + host) for host in SPAM_HOSTS) or SPAM_QUERY.search(url.query):
        raise WireError("Spam or tracking URL")


def audit_css(value: str) -> None:
    pending = list(tinycss2.parse_component_value_list(value, skip_comments=True))
    while pending:
        token = pending.pop()
        if token.type == "error" or (token.type == "at-keyword" and token.lower_value not in {"media", "supports"}):
            raise WireError("Unsafe CSS syntax")
        if token.type == "url" and not re.fullmatch(r"#[\w.:-]+", token.value):
            raise WireError("External CSS resource")
        if token.type == "function":
            if token.lower_name in {"image", "image-set", "-webkit-image-set", "src", "expression", "paint"}:
                raise WireError("Unsafe CSS function")
            if token.lower_name == "url":
                args = [arg for arg in token.arguments if arg.type != "whitespace"]
                if len(args) != 1 or args[0].type != "string" or not re.fullmatch(r"#[\w.:-]+", args[0].value):
                    raise WireError("External CSS resource")
            pending.extend(token.arguments)
        elif token.type in {"{} block", "[] block", "() block"}:
            pending.extend(token.content)


def audit_attrs(tag: str, attrs: dict[str, str], assets: set[str], *, strict: bool = True) -> None:
    if tag in ACTIVE_TAGS or (strict and tag not in DOM_TAGS):
        raise WireError("Disallowed HTML, MathML or SVG element")
    for name, value in attrs.items():
        local = name.lower().rsplit(":", 1)[-1]
        if local.startswith("on") or local in FORBIDDEN_ATTRS or name.lower() in FORBIDDEN_ATTRS:
            raise WireError("Disallowed DOM attribute")
        compact = re.sub(r"[\s\x00-\x1f]+", "", html.unescape(value)).lower()
        if compact.startswith(("javascript:", "vbscript:", "data:")) and not local.startswith(("data-", "aria-")):
            raise WireError("Unsafe DOM URL")
        if local == "style" or local in CSS_URL_ATTRS:
            audit_css(value)
        if local == "visual_asset" or (tag in {"img", "image"} and local in {"src", "href", "srcset"}):
            refs = [value]
            if local == "srcset":
                refs = []
                for candidate in value.split(","):
                    match = re.fullmatch(r"\s*(assets/\S+?)(?:\s+\d+(?:\.\d+)?[wx])?\s*", candidate)
                    if not match:
                        raise WireError("Disallowed image srcset")
                    refs.append(match[1])
            if any(ref not in assets for ref in refs):
                raise WireError("Image reference is outside the listed bundle assets")
        elif local == "href":
            if tag == "a":
                audit_link(value)
            elif not re.fullmatch(r"#[\w.:-]+", value):
                raise WireError("Disallowed resource reference")
        elif local in {"src", "srcset"}:
            raise WireError("Disallowed resource reference")


def html_tree(fragment: str) -> BeautifulSoup:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        return BeautifulSoup(fragment, "lxml")


def audit_html(fragment: str, assets: set[str], *, strict: bool = True) -> None:
    for tag in html_tree(fragment).find_all(True):
        attrs = {name: " ".join(value) if isinstance(value, list) else value for name, value in tag.attrs.items()}
        audit_attrs(tag.name.lower(), attrs, assets, strict=strict)
        if tag.name == "style":
            audit_css(tag.string or tag.get_text())


def audit_markdown(source: str, assets: set[str]) -> None:
    if not MARKUP.search(source):
        return

    fragments = []
    for token in MARKDOWN.parse(source):
        if token.type == "html_block":
            fragments.append(token.content)
        elif (
            token.type == "inline" and token.children
            and any(child.type == "html_inline" for child in token.children)
        ):
            # Retain text around raw tags without including code or generating Markdown links.
            inline = [child for child in token.children if child.type in {"html_inline", "text", "softbreak"}]
            fragments.append(MARKDOWN.renderer.renderInline(inline, MARKDOWN.options, {}))
    if fragments:
        audit_html("\n".join(fragments), assets, strict=False)


def audit_svg(data: bytes, assets: set[str]) -> None:
    try:
        parser = etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
        root = etree.fromstring(data, parser=parser)
        tree = root.getroottree()
        if (etree.QName(root).localname != "svg" or tree.docinfo.doctype
                or tree.xpath("//processing-instruction()")):
            raise WireError("SVG must be a static SVG document")
    except (etree.XMLSyntaxError, ValueError, LookupError):
        raise WireError("Invalid or unsafe SVG") from None
    for node in root.iter():
        if not isinstance(node.tag, str):
            if node.text:
                audit_privacy(node.text)
            continue
        name = etree.QName(node).localname.lower()
        attrs = {}
        for key, value in node.attrib.items():
            qualified = etree.QName(key)
            if qualified.namespace not in {None, "http://www.w3.org/1999/xlink", "http://www.w3.org/XML/1998/namespace"}:
                raise WireError("Unrecognized SVG attribute namespace")
            prefix = {
                None: "", "http://www.w3.org/1999/xlink": "xlink:",
                "http://www.w3.org/XML/1998/namespace": "xml:",
            }[qualified.namespace]
            attrs[prefix + qualified.localname] = value
        audit_attrs(name, attrs, assets)
        for value in (node.text, node.tail, *attrs.values()):
            if value:
                audit_privacy(value)
        if name == "style":
            audit_css(node.text or "")


def prose_text(markup: str, *, linguistic: bool = False) -> str:
    soup = html_tree(markup)
    for element in soup.find_all(("svg", "math", "pre", "code", "ph", "style")):
        if element.parent is not None:
            element.decompose()
    if linguistic:
        for citation in soup.select(".ltx_cite, .ltx_ref, .pf-citation, [role=doc-biblioref], [role=doc-noteref]"):
            if citation.parent is not None:
                citation.decompose()
    text = soup.get_text(" ", strip=True)
    return WEB_URL.sub("", text) if linguistic else text


def bundle_html(bundle: Bundle) -> Iterator[str | None]:
    if bundle.diagram:
        yield bundle.diagram.visual_html
    for block in bundle.blocks:
        yield block.en_html
        yield block.draft_zh_html
        yield block.polished_zh_html
        for placeholder in block.placeholders:
            yield placeholder.raw_html


def prose_letter_counts(text: str) -> tuple[int, int]:
    letters = cjk = 0
    for char in text:
        if char.isalpha():
            letters += 1
            cjk += unicodedata.name(char, "").startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
    return letters, cjk


def latin_word_count(text: str) -> int:
    prose = WEB_URL.sub(" ", text)
    return sum(
        all(unicodedata.name(char, "").startswith("LATIN ") for char in word if char not in "’'-")
        for word in WORD.findall(prose)
    )


def roster_text(markup: str) -> str:
    soup = html_tree(markup)
    for element in soup.find_all(("svg", "math", "pre", "code", "ph", "style")):
        if element.parent is not None:
            element.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    return re.sub(r"[ \t\r\f\v]+", " ", "".join(str(node) for node in soup.strings)).strip()


def is_preserved_contributor_roster(
    section_title: str, original: str, translation: str, *, original_html: str = "", translation_html: str = "",
) -> bool:
    has_roster_heading = bool(ROSTER_HEADING.search(section_title))
    source_raw = (roster_text(original_html) if original_html else "") or original
    target_raw = (roster_text(translation_html) if translation_html else "") or translation
    source = [item.strip() for item in ROSTER_SEPARATOR.split(source_raw) if item.strip()]
    if not source:
        return False
    source[0] = ROSTER_LABEL.sub("", source[0], count=1).strip()

    dropped_marker: str | None = None
    if len(source) >= 7:
        first = source[0]
        if ROSTER_ROLE_LINE.fullmatch(first):
            source = source[1:]
        elif len(first) == 1 and first.islower():
            dropped_marker = first
            source = source[1:]

    names = [words for item in source if (words := WORD.findall(item))]

    # The heading alone is insufficient. Check each source entry's name shape and token sequence.
    if len({tuple(name) for name in names if len(name) >= 2}) < 6:
        return False
    if not all(
        len(name) <= 6 and name[0][0].isupper()
        and (len(name) == 1 or sum(word[0].isupper() for word in name) >= 2)
        for name in names
    ):
        return False
    if not has_roster_heading and any(
        len(word) >= 2 and word[0].islower() and word.casefold() not in ROSTER_NAME_PARTICLES
        for name in names for word in name
    ):
        return False

    norm = lambda word: ROSTER_PUNCT.sub("", word).casefold()
    flat_source = [norm(word) for item in names for word in item]
    target_stripped = ROSTER_LABEL.sub("", target_raw, count=1).strip()
    target_stripped = ROSTER_CJK_PREFIX.sub("", target_stripped, count=1).strip()
    flat_target = [norm(word) for word in WORD.findall(target_stripped)]
    if dropped_marker and flat_target and flat_target[0] == dropped_marker:
        flat_target = flat_target[1:]
    return flat_source == flat_target


def is_preserved_code_block(original: str, translation: str) -> bool:
    if len(CODE_DECLARATION.findall(original)) < 2 or len(CODE_SYNTAX_CHARS.findall(original)) < 8:
        return False
    if "{" not in original and "def " not in original:
        return False
    src_tokens = [word.casefold() for word in WORD.findall(original)]
    tgt_tokens = [word.casefold() for word in WORD.findall(translation)]
    return len(src_tokens) >= 12 and src_tokens == tgt_tokens


def is_preserved_latex_math(original: str, translation: str) -> bool:
    if len(LATEX_COMMAND.findall(original)) < 3 or len(LATEX_MATH_SYNTAX.findall(original)) < 6:
        return False
    src_tokens = [word.casefold() for word in WORD.findall(original)]
    tgt_tokens = [word.casefold() for word in WORD.findall(translation)]
    if len(src_tokens) < 6 or src_tokens != tgt_tokens:
        return False
    stripped = LATEX_UNIT.sub(" ", LATEX_COMMAND.sub(" ", LATEX_ENV.sub(" ", original)))
    prose_words = [
        word for word in WORD.findall(stripped)
        if len(word) >= 3 and word.casefold() not in LATEX_MATH_FUNCS
    ]
    return len(prose_words) <= 4


def audit_bundle(bundle: Bundle, manifest: Manifest) -> tuple[int, int]:
    files = {file.path for file in manifest.files}
    assets = {path for path in files if path.startswith("assets/")}
    for fragment in bundle_html(bundle):
        if fragment and MARKUP.search(fragment):
            audit_html(fragment, assets)
    if bundle.paper.blog_md:
        audit_markdown(bundle.paper.blog_md, assets)
    if bundle.paper.insight:
        for point in bundle.paper.insight.insights:
            audit_markdown(point.body_md, assets)
    if (bundle.slug != manifest.slug or bundle.canonical_key != manifest.canonical_key
            or bundle.contributor != manifest.contributor):
        raise WireError("Bundle envelope disagrees with its manifest")
    versions = {version_number(version) for version in
                (bundle.arxiv_version, bundle.paper.arxiv_version, manifest.arxiv_version) if version is not None}
    if len(versions) > 1:
        raise WireError("Bundle arXiv versions disagree")
    for name in PaperCard.model_fields:
        if name != "arxiv_version" and name in manifest.model_fields_set:
            if getattr(bundle.paper, name) != getattr(manifest, name):
                raise WireError(f"Bundle paper field {name} disagrees with its manifest")
    if (bundle.paper.has_origin_pdf != ("origin.pdf" in files)
            or bundle.paper.has_dual_pdf != ("dual.pdf" in files)):
        raise WireError("Bundle PDF flags disagree with the file list")
    if not (bundle.paper.one_line_summary or "").strip() or not (set(bundle.paper.tags) & PAPER_DOMAIN_LABELS.keys()):
        raise WireError("Bundle requires a summary and at least one canonical domain tag")
    for ref in (bundle.paper.icon_rel_path, bundle.paper.cover_rel_path):
        if ref is not None and ref not in assets:
            raise WireError("Paper image reference is missing from files")
    for url in (bundle.paper.source_url, bundle.paper.original_url):
        if url:
            audit_link(url)
    if bundle.paper.front_matter:
        for link in bundle.paper.front_matter.links:
            audit_link(link.url)

    eligible = translated = 0
    total_letters = total_cjk = 0
    substantial = low_cjk = 0
    seen_ids, seen_order = set(), set()
    for block in bundle.blocks:
        if block.block_id in seen_ids or block.order_index in seen_order:
            raise WireError("Duplicate block ID or order index")
        seen_ids.add(block.block_id)
        seen_order.add(block.order_index)
        audit_attrs(block.dom_tag.lower(), block.dom_attrs, assets)
        for value in strings(block.model_dump(exclude_none=True)):
            for match in WEB_URL.finditer(html.unescape(value)):
                url = match[0].rstrip(").,;!")
                audit_link("https:" + url if url.startswith("//") else url)

        original = prose_text(block.en_html) or block.en_plain or block.en_text
        # PaperFlow also emits structural passthroughs and untranslatable visual blocks.
        prose = re.findall(r"[^\W\d_]{2,}", original, flags=re.UNICODE)
        reference_section = bool(re.fullmatch(r"(?:references|bibliography|参考文献)\s*", block.section_title, re.IGNORECASE))
        expected_translation = block.translatable or (
            len(prose) >= 5 and block.dom_attrs.get("visual_asset") is None and not reference_section
            and block.kind != "passthrough"
        )
        eligible += int(expected_translation)
        markup = block.active_translation()
        active = prose_text(markup)
        if expected_translation and active:
            translated += 1
        if not active or block.kind in NON_PROSE_KINDS:
            continue
        text = prose_text(markup, linguistic=True)
        letters, cjk = prose_letter_counts(text)
        total_letters += letters
        total_cjk += cjk

        if block.kind not in SUBSTANTIAL_PROSE_KINDS:
            continue
        length = sum(not char.isspace() for char in text)
        if length < 80 or latin_word_count(original) < 12:
            continue
        if is_preserved_contributor_roster(
            block.section_title, original, text, original_html=block.en_html, translation_html=markup,
        ) or is_preserved_code_block(original, text) or is_preserved_latex_math(original, text):
            continue
        if length >= 150 and not cjk:
            raise WireError("Substantial translated prose of at least 150 characters has no CJK text")
        substantial += 1
        low_cjk += not letters or cjk * 10 < letters

    if not eligible or translated * 10 < eligible * 9:
        raise WireError("Translation coverage is below 90%")
    if not total_letters or total_cjk * 100 < total_letters * 28:
        raise WireError("Document-wide CJK ratio is below 28%")
    if low_cjk * 100 > substantial * 5:
        raise WireError("More than 5% of substantial translations have a CJK ratio below 10%")
    return eligible, translated
