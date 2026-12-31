from __future__ import annotations

import base64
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
ADVANCED_MAIN = "b" * 40
GITHUB_BASE = "https://api.github.com/repos/paperflow/library"
STAGING_UUID = "12345678-1234-4321-8000-123456789abc"
STAGING = f"reader-one/{STAGING_UUID}"
ANON_STAGING = f"_anon/{STAGING_UUID}"
PNG = b"\x89PNG\r\n\x1a\n" + b"fixture" * 900
PDF = b"%PDF-1.7\n" + b"fixture" * 900


@pytest.fixture(autouse=True)
def retry_sleeps(monkeypatch):
    delays = []
    monkeypatch.setattr("scripts.retry.sleep", delays.append)
    monkeypatch.setattr("scripts.retry._deadline", float("inf"))
    return delays


@pytest.fixture
def make_submission(tmp_path):
    def make(*, mutate=None, assets=None, key="arxiv:2501.12948", version="v2", doi=None,
             github_login="Reader-One", staging=STAGING):
        slug = slug_for(key)
        arxiv = key[6:] if key.startswith("arxiv:") else None
        doi = key[4:] if key.startswith("doi:") else doi
        revision_version = version if arxiv else None
        contributor = {
            "github_login": github_login, "submitted_at": "2026-12-30T12:00:00Z",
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


def compare_json(old_sha, commits, files):
    return {
        "status": "ahead", "ahead_by": len(commits), "behind_by": 0, "total_commits": len(commits),
        "base_commit": {"sha": old_sha}, "merge_base_commit": {"sha": old_sha},
        "commits": [{"sha": sha, "parents": [{"sha": parent}]} for parent, sha in zip([old_sha, *commits], commits)],
        "files": files,
    }


@pytest.fixture
def mock_manifest_at(respx_mock):
    def mock(commit, manifest, blob, *, mode="100644", root_entries=()):
        root, papers, slug = (hashlib.sha1(f"{commit}/{key}".encode()).hexdigest() for key in ("root", "papers", "slug"))
        respx_mock.get(f"{GITHUB_BASE}/git/commits/{commit}").respond(json={"tree": {"sha": root}})
        for tree, path, target, entry_mode in [
            (root, "papers", papers, "040000"), (papers, manifest.slug, slug, "040000"),
            (slug, "manifest.json", blob, mode),
        ]:
            entries = [{"path": path, "sha": target, "mode": entry_mode}]
            if tree == root:
                entries.extend(root_entries)
            respx_mock.get(f"{GITHUB_BASE}/git/trees/{tree}").respond(json={"truncated": False, "tree": entries})
        raw = wire_json(manifest.model_dump())
        return respx_mock.get(f"{GITHUB_BASE}/git/blobs/{blob}").respond(json={
            "encoding": "base64", "size": len(raw), "content": base64.b64encode(raw).decode(),
        })

    return mock


@pytest.fixture
def mock_main_advance(make_submission, mock_manifest_at, respx_mock):
    def mock(case, manifest, old_sha=HEAD, new_sha=ADVANCED_MAIN):
        route = respx_mock.get(f"{GITHUB_BASE}/compare/{old_sha}...{new_sha}")
        if case == "transient":
            return route.respond(502)
        blob = "c" * 40
        path = "papers/arxiv_2501.12949/manifest.json"
        if case == "same_slug":
            path = f"papers/{manifest.slug}/manifest.json"
        elif case == "workflow":
            path = ".github/workflows/pr-gate.yml"
        elif case == "non_manifest":
            path = "papers/arxiv_2501.12949/bundle.json"
        elif case in {"disjoint", "same_arxiv", "same_doi", "symlink"}:
            changed, _ = make_submission(key="doi:10.1234/test" if case == "same_arxiv" else "arxiv:2501.12949")
            if case == "same_arxiv":
                changed = changed.model_copy(update={"arxiv_id": manifest.arxiv_id})
            if case == "same_doi":
                changed = changed.model_copy(update={"doi": manifest.doi})
            path = f"papers/{changed.slug}/manifest.json"
            mock_manifest_at(new_sha, changed, blob, mode="120000" if case == "symlink" else "100644")
        data = compare_json(old_sha, [new_sha], [{"filename": path, "sha": blob, "status": "added"}])
        if case == "truncated":
            data.update(total_commits=251, ahead_by=251)
        return route.respond(json=data)

    return mock
