"""Regenerate the marked README table from the repository's paper manifests."""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path
from urllib.parse import quote

from scripts.common import Manifest, WireError, load_manifests

CATALOG_START = "<!-- PAPERFLOW_CATALOG_START -->"
CATALOG_END = "<!-- PAPERFLOW_CATALOG_END -->"
SITE = "https://paperflow.nowlab.app"


def _escape_cell(text: str) -> str:
    cleaned = " ".join(text.split())
    return re.sub(r"([\\`*_\[\]~|])", r"\\\1", html.escape(cleaned, quote=False))


def _nowrap_cjk(text: str) -> str:
    return "&#8288;".join(text)


def _nowrap_handle(text: str) -> str:
    return text.replace("-", "&#8288;-&#8288;")


def catalog_row(manifest: Manifest) -> str:
    en_raw = " ".join(manifest.title.split())
    zh_raw = " ".join((manifest.title_zh or "").split())
    en_title = _escape_cell(en_raw)
    if zh_raw and zh_raw.casefold() != en_raw.casefold():
        title = f"**{en_title}**<br><sub>{_escape_cell(zh_raw)}</sub>"
    else:
        title = f"**{en_title}**"

    year = manifest.year or "—"
    login = manifest.contributor.github_login
    contributor = _nowrap_handle(f"@{login}") if login else _nowrap_cjk("匿名")

    entry = f"[**{_nowrap_cjk('精读')}**]({SITE}/?paper={manifest.slug})"
    identifier = manifest.arxiv_id or manifest.doi
    if identifier:
        origin = "https://arxiv.org/abs/" if manifest.arxiv_id else "https://doi.org/"
        entry = f"{entry}&nbsp;·&nbsp;[{_nowrap_cjk('原文')}]({origin}{quote(identifier)})"
    return f"| {title} | {year} | {contributor} | {entry} |"


def sync_readme_catalog(repo_root: Path, manifests: list[Manifest], max_rows: int | None = None) -> bool:
    if max_rows is not None and max_rows < 0:
        raise WireError("README catalog row limit cannot be negative")
    readme = repo_root / "README.md"
    if readme.is_symlink():
        raise WireError("README.md must be a regular file")
    original = readme.read_bytes().decode("utf-8")
    if original.count(CATALOG_START) != 1 or original.count(CATALOG_END) != 1:
        raise WireError("README.md must have one catalog marker pair")
    start = original.index(CATALOG_START) + len(CATALOG_START)
    end = original.index(CATALOG_END)
    if start > end:
        raise WireError("README.md catalog markers are out of order")

    # The manifest schema records its creation time as contributor.submitted_at.
    papers = sorted(manifests, key=lambda paper: (paper.year or 0, paper.contributor.submitted_at, paper.slug), reverse=True)
    visible = papers if max_rows is None else papers[:max_rows]
    rows = [
        f"| 论文 | {_nowrap_cjk('年份')} | {_nowrap_cjk('贡献者')} | {_nowrap_cjk('入口')} |",
        "| :--- | :---: | :---: | :---: |",
    ]
    rows.extend(catalog_row(paper) for paper in visible)
    if max_rows is not None and len(papers) > max_rows:
        rows += ["", f"当前共收录 **{len(papers)}** 篇（仅展示最新 {max_rows} 篇），"
                   f"完整列表请访问 [paperflow.nowlab.app]({SITE})。"]
    elif papers:
        rows += ["", f"共收录 **{len(papers)}** 篇，支持页面内 `Ctrl+F` / `⌘F` 检索；"
                   f"在线书库请访问 [paperflow.nowlab.app]({SITE})。"]
    newline = "\r\n" if original.startswith("\r\n", start) else "\n"
    content = newline.join(["", "", *rows, "", ""])
    if content == original[start:end]:
        return False
    readme.write_bytes((original[:start] + content + original[end:]).encode("utf-8"))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        sync_readme_catalog(args.repo_root, load_manifests(args.repo_root))
        return 0
    except (OSError, UnicodeError, WireError) as exc:
        print(f"README sync failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
