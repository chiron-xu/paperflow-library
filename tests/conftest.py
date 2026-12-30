from __future__ import annotations

import hashlib

import pytest

from scripts.common import (
    Manifest,
    ManifestFile,
    file_type,
    revision_for,
    slug_for,
    wire_json,
)

TITLE = "Efficient attention for long scientific documents"
AUTHORS = ["Ava Green", "Bing Lin"]
HEAD = "a" * 40
STAGING = "reader-one/12345678-1234-4321-8000-123456789abc"
PNG = b"\x89PNG\r\n\x1a\n" + b"fixture" * 900
PDF = b"%PDF-1.7\n" + b"fixture" * 900


@pytest.fixture
def make_submission(tmp_path):
    def make(*, mutate=None, assets=None, key="arxiv:2501.12948", version="v2", doi=None, staging=STAGING):
        slug = slug_for(key)
        arxiv = key[6:] if key.startswith("arxiv:") else None
        doi = key[4:] if key.startswith("doi:") else doi
        revision_version = version if arxiv else None
        contributor = {
            "github_login": "Reader-One", "submitted_at": "2026-12-30T12:00:00Z",
            "app_version": "1.0.0", "models_used": None,
        }
        card = {
            "canonical_key": key, "arxiv_id": arxiv, "arxiv_version": revision_version, "doi": doi,
            "title": TITLE, "title_zh": "面向长篇科学文档的高效注意力", "authors": AUTHORS,
            "tags": ["foundation", "attention"], "one_line_summary": "论文介绍了一种高效注意力方法。",
        }
        paper = dict(card, abstract_en=TITLE, abstract_zh="本研究探索长文档中的注意力计算。",
                     pipeline_state="completed", has_origin_pdf=True, total_blocks=100, translated_blocks=100)
        block = {
            "block_id": "b_0001", "order_index": 0, "kind": "paragraph", "translatable": True,
            "section_title": "Introduction", "en_text": "Scientific documents require efficient attention models.",
            "en_html": "<p>Scientific documents require efficient attention models.</p>",
            "draft_zh_html": "<p>科学文档需要高效的注意力模型。</p>",
        }
        bundle = {
            "schema_version": 1, "canonical_key": key, "slug": slug, "arxiv_version": revision_version,
            "exported_at": "2026-12-30T12:00:00Z", "contributor": contributor, "paper": paper, "blocks": [block],
        }
        if mutate:
            mutate(bundle)
        data = {"origin.pdf": PDF, **(assets or {})}
        files = [ManifestFile(path=path, content_type=file_type(path), size=len(body),
                              sha256=hashlib.sha256(body).hexdigest()) for path, body in data.items()]
        revision = revision_for(files, bundle)
        data["bundle.json"] = wire_json(dict(bundle, revision=revision))
        data_file = data["bundle.json"]
        files.insert(0, ManifestFile(path="bundle.json", content_type="application/json",
                                     size=len(data_file), sha256=hashlib.sha256(data_file).hexdigest()))
        manifest = Manifest(schema_version=1, slug=slug, revision=revision, contributor=contributor,
                            staging_id=staging, files=files, **card)
        idx = len(list(tmp_path.iterdir()))
        root = tmp_path / f"submission-{idx}" / slug
        root.mkdir(parents=True)
        (root / "manifest.json").write_bytes(wire_json(manifest.model_dump()))
        for path, body in data.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        return manifest, root

    return make
