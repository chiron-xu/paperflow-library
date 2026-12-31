import re

import pytest
from markdown_it import MarkdownIt

from scripts.common import WireError
from scripts.readme_sync import CATALOG_END, CATALOG_START, sync_readme_catalog
from tests.conftest import ANON_STAGING


def test_sync_updates_only_table_and_escapes_titles(tmp_path, make_submission):
    manifest, _ = make_submission(key="doi:10.1234/example(foo)")
    manifest = manifest.model_copy(update={
        "title": "Paper | Title [v1] <orig>\nline2",
        "title_zh": "A | B [example] <name>\ncontinued",
        "year": 2026,
    })
    readme = tmp_path / "README.md"
    prefix = f"Before\r\n{CATALOG_START}"
    suffix = f"{CATALOG_END}\r\nAfter"
    readme.write_bytes(f"{prefix}\r\nold content\r\n{suffix}".encode())

    assert sync_readme_catalog(tmp_path, [manifest])
    updated = readme.read_bytes().decode()
    assert updated.startswith(prefix) and updated.endswith(suffix)
    assert r"**Paper \| Title \[v1\] &lt;orig&gt; line2**<br><sub>A \| B \[example\] &lt;name&gt; continued</sub>" in updated
    table = updated[len(prefix):-len(suffix)]
    assert "| 论文 | 年&#8288;份 | 贡&#8288;献&#8288;者 | 入&#8288;口 |" in table
    assert "arXiv / DOI" not in table
    assert "`10.1234/example(foo)`" not in table
    rendered = MarkdownIt("commonmark", {"html": True}).enable("table").render(table)
    assert "<strong>Paper | Title [v1] &lt;orig&gt; line2</strong><br><sub>A | B [example] &lt;name&gt; continued</sub>" in rendered
    assert 'href="https://doi.org/10.1234/example%28foo%29"' in rendered
    assert "@Reader\u2060-\u2060One" in rendered
    assert f"https://paperflow.nowlab.app/?paper={manifest.slug}" in rendered
    assert not sync_readme_catalog(tmp_path, [manifest])
    assert readme.read_bytes().decode() == updated


def test_sync_omits_duplicate_chinese_subtitle_when_identical(tmp_path, make_submission):
    manifest, _ = make_submission(key="arxiv:2512.13961")
    manifest = manifest.model_copy(update={"title": "Olmo 3", "title_zh": "Olmo 3", "year": 2025})
    readme = tmp_path / "README.md"
    readme.write_text(f"{CATALOG_START}\n{CATALOG_END}\n", encoding="utf-8")

    assert sync_readme_catalog(tmp_path, [manifest])
    content = readme.read_text(encoding="utf-8")
    assert "| **Olmo 3** | 2025 |" in content
    assert "<br><sub>" not in content


def test_sync_shows_full_paper_list_by_default_and_supports_optional_limit(tmp_path, make_submission):
    papers = []
    for i in range(25):
        manifest, _ = make_submission(key=f"arxiv:2501.{i:05d}")
        submitted_at = "2026-12-31T00:00:00Z" if i == 1 else "2026-12-30T00:00:00Z"
        contributor = manifest.contributor.model_copy(update={"submitted_at": submitted_at})
        year = {0: None, 2: 2026}.get(i, 2025)
        papers.append(manifest.model_copy(update={"year": year, "contributor": contributor}))
    readme = tmp_path / "README.md"
    readme.write_text(f"{CATALOG_START}\n{CATALOG_END}\n", encoding="utf-8")

    assert sync_readme_catalog(tmp_path, papers)
    content = readme.read_text(encoding="utf-8")
    expected_all = [papers[2], papers[1], *reversed(papers[3:]), papers[0]]
    assert re.findall(r"arxiv.org/abs/(\d{4}\.\d{5})", content) == [paper.arxiv_id for paper in expected_all]
    assert "共收录 **25** 篇" in content
    assert "仅展示最新" not in content

    assert sync_readme_catalog(tmp_path, papers, max_rows=20)
    capped = readme.read_text(encoding="utf-8")
    assert len(re.findall(r"arxiv.org/abs/(\d{4}\.\d{5})", capped)) == 20
    assert "当前共收录 **25** 篇（仅展示最新 20 篇）" in capped


def test_sync_renders_anonymous_contributor(tmp_path, make_submission):
    manifest, _ = make_submission(github_login=None, staging=ANON_STAGING)
    readme = tmp_path / "README.md"
    readme.write_text(f"{CATALOG_START}\n{CATALOG_END}\n", encoding="utf-8")

    assert sync_readme_catalog(tmp_path, [manifest])
    updated = readme.read_text(encoding="utf-8")
    rendered = MarkdownIt("commonmark", {"html": True}).enable("table").render(updated)
    assert re.search(r"<td[^>]*>匿\u2060名</td>", rendered)


def test_sync_fails_closed_on_ambiguous_catalog_markers(tmp_path):
    readme = tmp_path / "README.md"
    content = f"{CATALOG_START}\n{CATALOG_START}\n{CATALOG_END}\n"
    readme.write_text(content, encoding="utf-8")
    with pytest.raises(WireError, match="one catalog marker pair"):
        sync_readme_catalog(tmp_path, [])
    assert readme.read_text(encoding="utf-8") == content
