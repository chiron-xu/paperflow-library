import json
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

from scripts import publish as publish_mod
from scripts.publish import CATALOG_KEY, publish
from scripts.s3_client import S3Error
from tests.conftest import ANON_STAGING, PNG, STAGING as AUTH_STAGING_ID

STAGING, PUBLIC = "nowlab-paperflow-staging", "nowlab-paperflow"


class Store:
    def __init__(self):
        self.data = {}
        self.calls = []
        self._lock = threading.Lock()

    def head_object(self, bucket, key):
        with self._lock:
            item = self.data.get((bucket, key))
            return httpx.Headers(item[1]) if item is not None else None

    def verified_etag(self, bucket, key, *, size, sha256):
        import hashlib
        with self._lock:
            data = self.data[(bucket, key)][0]
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise S3Error("Source mismatch")
        return '"verified"'

    def copy_object(self, source_bucket, source_key, bucket, key, *, content_type, cache_control, sha256, source_etag):
        assert source_etag == '"verified"'
        with self._lock:
            self.calls.append(("copy", source_bucket, source_key, bucket, key))
            body = self.data[(source_bucket, source_key)][0]
            self.calls.append(("put", bucket, key))
            self.data[(bucket, key)] = (body, httpx.Headers({
                "content-type": content_type,
                "content-length": str(len(body)),
                "cache-control": cache_control,
                "x-amz-meta-sha256": sha256,
            }))

    def put_object(self, bucket, key, body, *, content_type, cache_control):
        with self._lock:
            self.calls.append(("put", bucket, key))
            self.data[(bucket, key)] = (body, httpx.Headers({
                "content-type": content_type, "content-length": str(len(body)), "cache-control": cache_control,
            }))

    def get_object(self, bucket, key, *, allow_missing):
        with self._lock:
            item = self.data.get((bucket, key))
            return SimpleNamespace(status_code=200, content=item[0], headers=httpx.Headers(item[1])) if item else SimpleNamespace(status_code=404)

    def delete_object(self, bucket, key):
        with self._lock:
            self.calls.append(("delete", bucket, key))
            self.data.pop((bucket, key), None)


def populate(store, manifest, root):
    for file in manifest.files:
        store.put_object(STAGING, f"staging/{manifest.staging_id}/{file.path}", (root / file.path).read_bytes(),
                         content_type=file.mime, cache_control="private")
    store.calls.clear()


def gate_for(manifest):
    return {"pr": 3, "arxiv_version": 10, "staging_id": manifest.staging_id, "revision": manifest.revision}


@pytest.mark.parametrize(("github_login", "staging_id"), [
    ("Reader-One", AUTH_STAGING_ID), (None, ANON_STAGING),
], ids=["github", "anonymous"])
def test_explicit_promotion_lean_catalog_and_idempotent_rerun(make_submission, github_login, staging_id):
    manifest, root = make_submission(github_login=github_login, staging=staging_id,
                                     version=None, assets={"assets/listed.png": PNG})
    store = Store()
    populate(store, manifest, root)
    hidden = f"staging/{manifest.staging_id}/assets/unlisted.png"
    store.put_object(STAGING, hidden, PNG, content_type="image/png", cache_control="private")
    store.put_object(STAGING, "preview-index/pr-3.json", b"{}", content_type="application/json", cache_control="private")
    catalog, copied = publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None)
    assert copied == 3
    assert (STAGING, f"staging/{staging_id}/bundle.json") not in store.data
    assert (STAGING, hidden) in store.data
    assert (STAGING, "preview-index/pr-3.json") not in store.data
    out = [action[-1] for action in store.calls if action[0] == "copy"]
    assert out[-1] == f"published/{manifest.prefix}/bundle.json"
    assert set(out[:-1]) == {f"published/{manifest.prefix}/{path}" for path in ("origin.pdf", "assets/listed.png")}
    assert all(
        store.head_object(PUBLIC, path)["cache-control"] == "public, max-age=31536000, immutable"
        for path in out
    )
    data, headers = store.data[(PUBLIC, "published/catalog.json")]
    assert headers["cache-control"] == "public, max-age=60, stale-while-revalidate=120"
    paper = json.loads(data)["papers"][0]
    assert paper["published_prefix"] == manifest.prefix
    assert paper["arxiv_version"] == "v10"
    assert paper["contributor"] == {"github_login": github_login}
    assert {"staging_id", "files", "abstract_en", "abstract_zh"}.isdisjoint(paper)
    store.calls.clear()
    assert publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None) == (catalog, 0)
    assert not store.calls


def test_bad_staging_bytes_can_never_be_copied(make_submission):
    manifest, root = make_submission()
    store = Store()
    populate(store, manifest, root)
    store.data[(STAGING, f"staging/{manifest.staging_id}/origin.pdf")] = (b"tampered", {})
    with pytest.raises(S3Error, match="Source mismatch"):
        publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None)
    assert not store.calls


def test_partial_publish_keeps_staging_until_catalog_write(make_submission):
    manifest, root = make_submission()
    store = Store()
    populate(store, manifest, root)

    def moved():
        raise S3Error("Main moved")

    with pytest.raises(S3Error, match="Main moved"):
        publish(store, [manifest], gate_for=gate_for, assert_main=moved)
    assert (PUBLIC, CATALOG_KEY) not in store.data
    assert (STAGING, f"staging/{manifest.staging_id}/bundle.json") in store.data
    assert publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None)[1] == 0
    assert (PUBLIC, CATALOG_KEY) in store.data


def test_superseded_mid_publish_defers_cleanly_in_actions_and_fails_locally(tmp_path, monkeypatch, make_submission):
    manifest, root = make_submission()
    manifest_path = tmp_path / "papers" / manifest.slug / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest.model_dump()), encoding="utf-8")
    store = Store()
    populate(store, manifest, root)

    calls = iter(["a" * 40, "b" * 40, "b" * 40])
    out_file = tmp_path / "github_output.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "argv", ["publish", "--repo-root", str(tmp_path)])
    monkeypatch.setattr(publish_mod, "checkout_sha", lambda _: "a" * 40)
    monkeypatch.setattr(publish_mod, "merged_gate", lambda gh, repo_root, m: gate_for(m))
    monkeypatch.setattr(publish_mod.GitHub, "from_env", classmethod(lambda cls, http: SimpleNamespace(
        main_head=lambda: next(calls),
        papers_tree_sha=lambda sha: "1" * 40 if sha == "a" * 40 else "2" * 40,
    )))
    monkeypatch.setattr(publish_mod.S3Client, "from_env", classmethod(lambda cls, http, prefix: store))

    assert publish_mod.main() == 0
    assert "published=false\n" in out_file.read_text(encoding="utf-8")
    assert (PUBLIC, CATALOG_KEY) not in store.data
    assert (STAGING, f"staging/{manifest.staging_id}/bundle.json") in store.data

    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert publish_mod.main() == 1


def test_non_papers_main_advance_still_publishes(tmp_path, monkeypatch):
    out_file = tmp_path / "github_output.txt"
    (tmp_path / "papers").mkdir()
    store = Store()
    monkeypatch.setenv("GITHUB_OUTPUT", str(out_file))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(sys, "argv", ["publish", "--repo-root", str(tmp_path)])
    monkeypatch.setattr(publish_mod, "checkout_sha", lambda _: "a" * 40)
    monkeypatch.setattr(publish_mod.GitHub, "from_env", classmethod(lambda cls, http: SimpleNamespace(
        main_head=lambda: "b" * 40,
        papers_tree_sha=lambda sha: "1" * 40,
    )))
    monkeypatch.setattr(publish_mod.S3Client, "from_env", classmethod(lambda cls, http, prefix: store))

    assert publish_mod.main() == 0
    assert "published=true\n" in out_file.read_text(encoding="utf-8")
    assert (PUBLIC, CATALOG_KEY) in store.data


def test_concurrent_verify_and_copy_keeps_bundle_strictly_last(make_submission):
    manifest, root = make_submission(assets={"assets/fig1.png": PNG, "assets/fig2.png": PNG})
    verify_barrier = threading.Barrier(2, timeout=5)
    copy_barrier = threading.Barrier(2, timeout=5)
    bundle_saw_all_assets = False

    class BarrierStore(Store):
        def verified_etag(self, bucket, key, *, size, sha256):
            if key.endswith(("assets/fig1.png", "assets/fig2.png")):
                verify_barrier.wait()
            return super().verified_etag(bucket, key, size=size, sha256=sha256)

        def copy_object(self, source_bucket, source_key, bucket, key, *, content_type, cache_control, sha256, source_etag):
            nonlocal bundle_saw_all_assets
            if key.endswith(("assets/fig1.png", "assets/fig2.png")):
                copy_barrier.wait()
            elif key.endswith("/bundle.json"):
                with self._lock:
                    copied_now = {c[-1] for c in self.calls if c[0] == "copy"}
                expected = {
                    f"published/{manifest.prefix}/{path}"
                    for path in ("origin.pdf", "assets/fig1.png", "assets/fig2.png")
                }
                bundle_saw_all_assets = expected.issubset(copied_now)
            super().copy_object(
                source_bucket, source_key, bucket, key,
                content_type=content_type, cache_control=cache_control, sha256=sha256, source_etag=source_etag,
            )

    store = BarrierStore()
    populate(store, manifest, root)
    _, copied = publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None, max_workers=4)
    assert copied == 4
    assert bundle_saw_all_assets is True
    out = [action[-1] for action in store.calls if action[0] == "copy"]
    assert out[-1] == f"published/{manifest.prefix}/bundle.json"


def test_bad_staging_file_among_multiple_assets_blocks_all_copies(make_submission):
    manifest, root = make_submission(assets={"assets/fig1.png": PNG, "assets/fig2.png": PNG})
    store = Store()
    populate(store, manifest, root)
    store.data[(STAGING, f"staging/{manifest.staging_id}/assets/fig2.png")] = (b"tampered", httpx.Headers())
    with pytest.raises(S3Error, match="Source mismatch"):
        publish(store, [manifest], gate_for=gate_for, assert_main=lambda: None, max_workers=4)
    assert not store.calls


def test_concurrent_multi_manifest_publish_and_cleanup(make_submission):
    m1, r1 = make_submission(key="arxiv:2601.10001", github_login="Reader-One", staging=AUTH_STAGING_ID, assets={"assets/a.png": PNG})
    m2, r2 = make_submission(key="arxiv:2601.10002", github_login=None, staging=ANON_STAGING, assets={"assets/b.png": PNG})
    store = Store()
    populate(store, m1, r1)
    populate(store, m2, r2)
    store.put_object(STAGING, "preview-index/pr-11.json", b"{}", content_type="application/json", cache_control="private")
    store.put_object(STAGING, "preview-index/pr-12.json", b"{}", content_type="application/json", cache_control="private")
    store.calls.clear()

    pr_map = {m1.slug: 11, m2.slug: 12}

    def multi_gate(manifest):
        return {"pr": pr_map[manifest.slug], "arxiv_version": 1, "staging_id": manifest.staging_id, "revision": manifest.revision}

    catalog, copied = publish(store, [m1, m2], gate_for=multi_gate, assert_main=lambda: None, max_workers=4)
    assert copied == 6
    assert len(catalog.papers) == 2
    out = [action[-1] for action in store.calls if action[0] == "copy"]
    assert all(path.endswith("/bundle.json") for path in out[-2:])
    assert all(not path.endswith("/bundle.json") for path in out[:-2])
    assert (STAGING, "preview-index/pr-11.json") not in store.data
    assert (STAGING, "preview-index/pr-12.json") not in store.data
    store.calls.clear()
    assert publish(store, [m1, m2], gate_for=multi_gate, assert_main=lambda: None, max_workers=4) == (catalog, 0)
    assert not store.calls
