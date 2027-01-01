import json
import subprocess
import sys
from dataclasses import replace

import httpx
import pytest

from scripts.common import (
    Manifest,
    PreviewIndex,
    WireError,
    sign_preview_token,
    slug_for,
    verify_preview_token,
    version_number,
)
from scripts.github import Pull, Superseded, trusted_submitter
from scripts.pr_gate import (
    DuplicateSubmission,
    LocalBundle,
    StagingBundle,
    StagingUnavailable,
    audit,
    compare_main,
    verify_submission_binding,
)
from tests.conftest import ANON_STAGING, HEAD, PDF, PNG, STAGING


def offline(manifest, root, main=None):
    with httpx.Client() as http:
        return audit(http, manifest, LocalBundle(root), main or [], skip_network=True)


def test_valid_bundle_and_offline_cli(make_submission, tmp_path):
    manifest, root = make_submission(
        mutate=lambda bundle: bundle["blocks"][0].update(en_html='<p><img src="assets/plot.png"/> Attention</p>'),
        assets={"assets/plot.png": PNG, "assets/figure.svg": b'<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'},
    )
    outcome = offline(manifest, root)
    assert outcome["zero_scripts"]
    assert (outcome["translatable_blocks"], outcome["translated_blocks"], outcome["files_checked"]) == (1, 1, 4)
    cli = subprocess.run(
        [sys.executable, "-m", "scripts.pr_gate", "--mode", "local", "--skip-network",
         "--manifest", str(root / "manifest.json"), "--bundle-dir", str(root), "--repo-root", str(tmp_path)],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(cli.stdout)["status"] == "passed"


@pytest.mark.parametrize(("field", "value"), [
    ("diagram", {"visual_html": "<svg><script>void(0)</script></svg>"}),
    ("diagram", {"visual_html": "<svg ONLOAD='void(0)'><rect/></svg>"}),
    ("diagram", {"visual_html": "<iframe src='https://example.com'></iframe>"}),
    ("diagram", {"visual_html": "<svg><image href='https://example.com/tracker.png'/></svg>"}),
    ("diagram", {"visual_html": "<svg><use href='https://example.com/a.svg#x'/></svg>"}),
    ("diagram", {"visual_html": "<svg><style>@import 'https://example.com/custom.css';</style></svg>"}),
    ("diagram", {"visual_html": "<svg><rect style='fill:u\\72l(https://example.com/img.svg)'/></svg>"}),
    ("annotations", []),
    ("chat_threads", []),
    ("api_key", "x"),
    ("origin_pdf_path", None),
    ("quality_report", {}),
])
def test_rejects_schema_or_unsafe_dom(make_submission, field, value):
    manifest, root = make_submission(mutate=lambda bundle: bundle.update({field: value}))
    with pytest.raises(WireError):
        offline(manifest, root)


@pytest.mark.parametrize("field", ["en_html", "draft_zh_html", "polished_zh_html"])
def test_checks_all_blocks_and_translation_variants(make_submission, field):
    def mutate(bundle):
        original = bundle["blocks"][0]
        bundle["blocks"].extend(dict(original, block_id=f"b_{i}", order_index=i) for i in range(1, 25))
        bundle["blocks"][-1][field] = '<img src="https://example.org/pixel.png">'

    manifest, root = make_submission(mutate=mutate)
    with pytest.raises(WireError, match="Image reference"):
        offline(manifest, root)


@pytest.mark.parametrize("text", [
    "Read under /Users/alice/private", "Read under /home/bob/paper.pdf",
    "artifact %2Fhome%2Fbob%2Fpaper.pdf", r"from C:\private\file",
    "C:\\Users\\", r"D:\Program Files (x86)\example_app\paper.pdf",
    "Use D:/Analysis Files/Working Paper.pdf", r"Read D:\项目\论文.pdf",
    r"Read D:\experiments\archive\report.pdf",
    "file:///tmp/paper.pdf", "https://example.org/public and /home/bob/paper.pdf",
])
def test_rejects_local_paths(make_submission, text):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(en_text=text))
    with pytest.raises(WireError, match="local path"):
        offline(manifest, root)


@pytest.mark.parametrize("text", [
    r"$f:\mathbb{R}$",
    r"$f:\mathbb{R}^d \to \mathbb{R}$",
    r"$g:\mathcal{X}$",
    r"$T:\Omega$",
    r"$f:\operatorname\mathbb{R}$",
    r"$f:\operatorname\mathbb {R}$",
    r"$f:\alpha\to\beta$",
    "Read the repo/home/user/data and repo/Users/alice/data examples.",
])
def test_allows_latex_and_relative_home_paths(make_submission, text):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(en_text=text))
    assert offline(manifest, root)["translated_blocks"] == 1


@pytest.mark.parametrize("url", [
    "https://www.cms.org.cn/Home/comp/comp/cid/12.html",
    "http://example.org/home/bob/papers",
    "https://example.org/Users/alice/papers",
    "https://example.org/report%20archive/home/bob/papers",
    "https://example.org/O'Connor/home/bob/papers",
    "https://[2001:db8::1]/home/bob/papers",
])
def test_allows_http_urls_with_home_path_segments(make_submission, url):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(
        en_html=f'<p><a href="{url}">Visit the archive</a></p>', en_text=f"Visit {url}",
    ))
    assert offline(manifest, root)["translated_blocks"] == 1


def test_allows_token_prose_and_short_noncredential_values(make_submission):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(
        en_html="<p><span>Log the score for each token:</span> next, normalize the scores.</p>",
        en_text="Each token: normalization. In these examples, api-key: optional and bearer denotes a role.",
    ))
    assert offline(manifest, root)["translated_blocks"] == 1


@pytest.mark.parametrize("text", [
    "sk-" + "0" * 16,
    "sk-proj-" + "a0_" * 8,
    "sk-ant-" + "a0_" * 8,
    *[prefix + "0" * 36 for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "github_pat_")],
    "AKIA" + "0" * 16,
    "AIza" + "0" * 35,
    "xoxb-" + "000000-000000-test",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
    "Bearer " + "0" * 20,
    "https://example.org/?api_key=" + "0" * 16,
    *[f'{name} = "example-test-1234"' for name in (
        "api_key", "access_token", "auth-token", "client_secret", "private_key", "aws_secret_access_key",
    )],
    '{"access_token":"example-test-1234"}',
])
def test_rejects_credentials_in_bundle_text(make_submission, text):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(en_text=text))
    with pytest.raises(WireError, match="credential pattern"):
        offline(manifest, root)


def test_rejects_shortener_spam(make_submission):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(
        en_text="See https://tinyurl.com/test-value",
    ))
    with pytest.raises(WireError, match="Spam"):
        offline(manifest, root)


@pytest.mark.parametrize("fragment", [
    "<svg><foreignObject/></svg>",
    "<svg><rect onload='void(0)'/></svg>",
    "<?xml-stylesheet href='https://example.org/sheet.css'?><svg/>",
    "<!DOCTYPE svg><svg/>",
])
def test_svg_rejects_active_content(make_submission, fragment):
    manifest, root = make_submission(assets={"assets/plot.svg": fragment.encode()})
    with pytest.raises(WireError):
        offline(manifest, root)


@pytest.mark.parametrize(("path", "payload"), [
    ("bundle.json", b"{}"),
    ("origin.pdf", PDF[:-1] + b"!"),
])
def test_tampering_size_or_digest(make_submission, path, payload):
    manifest, root = make_submission()
    (root / path).write_bytes(payload)
    with pytest.raises(WireError, match="size|SHA-256"):
        offline(manifest, root)


def test_valid_byte_hash_but_invalid_revision(make_submission):
    manifest, root = make_submission()
    altered = manifest.model_copy(update={"revision": "0" * 12})
    with pytest.raises(WireError, match="Revision disagrees"):
        offline(altered, root)


def test_quality_does_not_trust_reported_counters(make_submission):
    def mutate(bundle):
        original = bundle["blocks"][0]
        bundle["blocks"].extend(
            dict(original, block_id=f"b_{i}", order_index=i, draft_zh_html=None, translatable=False)
            for i in range(1, 12)
        )

    manifest, root = make_submission(mutate=mutate)
    with pytest.raises(WireError, match="coverage"):
        offline(manifest, root)


@pytest.mark.parametrize(("selected", "passes"), [("draft", True), ("polished", False)])
def test_document_cjk_ratio_counts_active_translation_only(make_submission, selected, passes):
    manifest, root = make_submission(mutate=lambda bundle: bundle["blocks"][0].update(
        polished_zh_html="<p>Untranslated English prose</p>", active_zh_version=selected,
    ))
    if passes:
        assert offline(manifest, root)["translated_blocks"] == 1
    else:
        with pytest.raises(WireError, match="Document-wide CJK ratio"):
            offline(manifest, root)


@pytest.mark.parametrize(("cjk", "passes"), [(28, True), (27, False)])
def test_document_cjk_ratio_is_weighted_by_letters(make_submission, cjk, passes):
    def mutate(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{'中' * cjk}</p>"
        bundle["blocks"].append(dict(
            block, block_id="b_0002", order_index=1, kind="list_item",
            draft_zh_html=f"<p>{'a' * (100 - cjk)}</p>",
        ))
        bundle["blocks"].append(dict(
            block, block_id="b_0003", order_index=2, kind="heading",
            draft_zh_html=f"<h2>{'中' * 63}</h2>",
        ))

    manifest, root = make_submission(mutate=mutate)
    if passes:
        assert offline(manifest, root)["translated_blocks"] == 3
    else:
        with pytest.raises(WireError, match="Document-wide CJK ratio"):
            offline(manifest, root)


LONG_SOURCE = "One two three four five six seven eight nine ten eleven twelve."
CHINESE_PROSE = "本文使用细粒度实验验证方法有效性并逐项分析实验结果。" * 8


@pytest.mark.parametrize(("kind", "text"), [
    ("list_item", "• 通用任务：MMLU (5-shot)、BBH、Winogrande、OpenBookQA、CommonsenseQA"),
    ("caption", "图 21：Min-max/min-dist"),
    ("blockquote", "操作：git clone the repository then run the setup command to reproduce the benchmark"),
])
def test_english_heavy_lists_captions_and_quotes_pass_with_chinese_prose(make_submission, kind, text):
    def mutate(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].append(dict(
            block, block_id="b_0002", order_index=1, kind=kind,
            en_html=f"<p>{LONG_SOURCE}</p>", draft_zh_html=f"<p>{text}</p>",
        ))

    manifest, root = make_submission(mutate=mutate)
    assert offline(manifest, root)["translated_blocks"] == 2


def test_preserved_contributor_roster_is_not_a_substantial_prose_paragraph(make_submission):
    names = (
        "Adriana Amaro, Benjamin Andrews, Caroline Ashley, Desmond Bailey, Elizabeth Banks, "
        "Francesco Barker, Gabrielle Barnes, Harrison Bennett, Isabella Bishop, Jonathan Bowen"
    )

    def mutate(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].append(dict(
            block, block_id="roster", order_index=1, section_title="Appendix E Author List",
            en_html=f"<p>Research and Engineering. {names}</p>",
            draft_zh_html=f"<p>{names}</p>",
        ))

    manifest, root = make_submission(mutate=mutate)
    assert offline(manifest, root)["translated_blocks"] == 2


def test_br_separated_contributions_roster_with_punctuation_variants_passes(make_submission):
    en_names = "<br class='ltx_break'/>".join([
        "Tongtong Bai", "Yifan Bai", "Yiping Bao", "M. C.", "Angang Du",
        "H.S. Che", "Jianfeng Cai", "Xinyuan Cai", "Peizhou Cao",
    ])
    zh_names = "Tongtong Bai、Yifan Bai、Yiping Bao、M. C.、Ang’ang Du、H. S. Che、Jianfeng Cai、Xinyuan Cai、Peizhou Cao"

    def mutate(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].append(dict(
            block, block_id="roster_br", order_index=1, section_title="Appendix A Contributions",
            en_html=f"<p>{en_names}</p>",
            draft_zh_html=f"<p>{zh_names}</p>",
        ))

    manifest, root = make_submission(mutate=mutate)
    assert offline(manifest, root)["translated_blocks"] == 2


def test_subteam_role_marker_rosters_code_blocks_and_latex_urls_pass(make_submission):
    subteam_en = (
        "Sandhini Agarwal, Suchir Balaji, Mo Bavarian, Che Chang, "
        "Sheila Dunning, Leo Gao, Jonathan Gordon, Peter Hoeschele"
    )
    subteam_zh = subteam_en.replace(", ", "、")
    role_en = "<br/>".join([
        "Core contributors", "Aishwarya Kamath", "Johan Ferret", "Shreya Pathak",
        "Nino Vieillard", "Ramona Merhej", "Sarah Perrin", "Tatiana Matejovicova",
    ])
    role_zh = "核心贡献者：" + "、".join([
        "Aishwarya Kamath", "Johan Ferret", "Shreya Pathak",
        "Nino Vieillard", "Ramona Merhej", "Sarah Perrin", "Tatiana Matejovicova",
    ])
    marker_en = "<br/>".join([
        "a", "Sneha Kudugunta", "Dan Banica", "François-Xavier Aubet",
        "Anton Älgmyr", "Trevor Strohman", "Tomasz Kępa", "Ágoston Weisz",
    ])
    marker_zh = "a Sneha Kudugunta Dan Banica François-Xavier Aubet Anton Älgmyr Trevor Strohman Tomasz Kępa Ágoston Weisz"
    go_code = (
        'package main\nimport ("crypto/md5"\n"net/http")\n'
        'type User struct { ID string }\n'
        'func (u *User) token(secret string) string { key := []byte(secret); return string(key) }'
    )

    def mutate(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].extend([
            dict(block, block_id="subteam", order_index=1, section_title="Distributed training infrastructure",
                 en_html=f"<p>{subteam_en}</p>", draft_zh_html=f"<p>{subteam_zh}</p>"),
            dict(block, block_id="role_header", order_index=2, section_title="8 Discussion and Conclusion",
                 en_html=f"<p>{role_en}</p>", draft_zh_html=f"<p>{role_zh}</p>"),
            dict(block, block_id="marker_roster", order_index=3, section_title="11 Contributions and Acknowledgments",
                 en_html=f"<p>{marker_en}</p>", draft_zh_html=f"<p>{marker_zh}</p>"),
            dict(block, block_id="go_prompt", order_index=4, section_title="F.4 Prompt",
                 en_html=f"<p>{go_code}</p>", draft_zh_html=f"<p>{go_code}</p>"),
            dict(block, block_id="bib_latex_url", order_index=5, kind="passthrough", translatable=False,
                 section_title="References",
                 en_html="<p>{https://gamefaqs.gamespot.com/gameboy/367023-Pok\\'emon-red-version/faqs/64175}</p>",
                 draft_zh_html=""),
        ])

    manifest, root = make_submission(mutate=mutate)
    assert offline(manifest, root)["translated_blocks"] == 5


def test_preserved_raw_latex_math_passes_while_prose_with_latex_still_fails(make_submission):
    latex_eq = (
        r"\alpha=E_{x\sim q(x)}\left\{\begin{tabular}[]{@{}p{0.5cm}p{2cm}}$1$&amp;$lq(x)\leq p(x)$\\"
        r"$\frac{p(x)}{lq(x)}$&amp;$lq(x)&gt;p(x)$\\\end{tabular}\right."
        r"=E_{x\sim q(x)}\frac{p(x)}{max(p(x),lq(x))}=\sum_{x}\min(\frac{p(x)}{l},q(x))"
    )

    def mutate_ok(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].append(dict(
            block, block_id="raw_latex", order_index=1, kind="theorem", section_title="3.2 Calculating alpha",
            en_html=f"<p>{latex_eq}</p>", draft_zh_html=f"<p>{latex_eq}</p>",
        ))

    manifest, root = make_submission(mutate=mutate_ok)
    assert offline(manifest, root)["translated_blocks"] == 2

    prose_with_math = (
        r"We prove that for any target distribution $p(x)$ and draft distribution $q(x)$, "
        r"the expected acceptance probability $\alpha=\sum_{x}\min(p(x),q(x))$ holds under mild assumptions."
    )

    def mutate_bad(bundle):
        block = bundle["blocks"][0]
        block["draft_zh_html"] = f"<p>{CHINESE_PROSE}</p>"
        bundle["blocks"].append(dict(
            block, block_id="untranslated_prose", order_index=1, section_title="3.2 Proof",
            en_html=f"<p>{prose_with_math}</p>", draft_zh_html=f"<p>{prose_with_math}</p>",
        ))

    manifest_bad, root_bad = make_submission(mutate=mutate_bad)
    with pytest.raises(WireError, match="at least 150 characters has no CJK"):
        offline(manifest_bad, root_bad)


def test_real_backslash_href_attribute_is_still_rejected(make_submission):
    def mutate(bundle):
        bundle["blocks"][0]["en_html"] = '<p><a href="https://example.com\\bad">link</a></p>'

    manifest, root = make_submission(mutate=mutate)
    with pytest.raises(WireError, match="Unsafe link URL"):
        offline(manifest, root)


@pytest.mark.parametrize("kind", ["paragraph", "abstract", "theorem"])
def test_zero_cjk_paragraph_fails_even_when_document_and_share_pass(make_submission, kind):
    def mutate(bundle):
        block = bundle["blocks"][0]
        block.update(en_html=f"<p>{LONG_SOURCE}</p>", draft_zh_html=f"<p>{CHINESE_PROSE}</p>")
        bundle["blocks"].extend(dict(block, block_id=f"good_{i}", order_index=i) for i in range(1, 19))
        english = "repeat " * 25
        bundle["blocks"].append(dict(
            block, block_id="english", order_index=19, kind=kind, section_title="Contributors",
            draft_zh_html=f"<p>{english}</p>",
        ))

    manifest, root = make_submission(mutate=mutate)
    with pytest.raises(WireError, match="at least 150 characters has no CJK"):
        offline(manifest, root)


@pytest.mark.parametrize(("substantial", "bad_size", "bad_cjk", "source", "passes"), [
    (20, 80, 1, LONG_SOURCE, True),    # Exactly 5% below the paragraph threshold.
    (19, 80, 1, LONG_SOURCE, False),   # More than 5% below it.
    (2, 79, 1, LONG_SOURCE, True),     # Too short to count as substantial prose.
    (2, 80, 8, LONG_SOURCE, True),     # Exactly 10% CJK in the mixed paragraph.
    (2, 150, 0, "One two three four five six seven eight nine ten eleven. 中文", True),
])
def test_substantial_paragraph_thresholds(make_submission, substantial, bad_size, bad_cjk, source, passes):
    def mutate(bundle):
        block = bundle["blocks"][0]
        block.update(en_html=f"<p>{LONG_SOURCE}</p>", draft_zh_html=f"<p>{CHINESE_PROSE}</p>")
        bundle["blocks"].extend(
            dict(block, block_id=f"good_{i}", order_index=i) for i in range(1, substantial - 1)
        )
        mixed = "中" * bad_cjk + "a" * (bad_size - bad_cjk)
        bundle["blocks"].append(dict(
            block, block_id="mixed", order_index=substantial - 1,
            en_html=f"<p>{source}</p>", draft_zh_html=f"<p>{mixed}</p>",
        ))

    manifest, root = make_submission(mutate=mutate)
    if passes:
        assert offline(manifest, root)["translated_blocks"] == substantial
    else:
        with pytest.raises(WireError, match="More than 5% of substantial translations"):
            offline(manifest, root)


@pytest.mark.parametrize(("field", "value"), [("tags", ["llm"]), ("one_line_summary", None)])
def test_paper_summary_and_domain_requirements(make_submission, field, value):
    manifest, root = make_submission(mutate=lambda b: b["paper"].update({field: value}))
    comparable = manifest.model_copy(update={field: value})
    with pytest.raises(WireError, match="canonical domain"):
        offline(comparable, root)


def test_comparison_on_both_ids_and_numeric_versions(make_submission):
    v10, _ = make_submission(version="v10", doi="10.1234/test")
    v2, root = make_submission(version="v2", doi="10.1234/test")
    doi, _ = make_submission(key="doi:10.1234/test")
    with pytest.raises(WireError, match="different paper"):
        compare_main(doi, [v10], None)
    with pytest.raises(DuplicateSubmission, match="downgrade from v10 to v2"):
        offline(v2, root, [v10])
    upgrade = compare_main(v10, [v2], 10)
    assert not upgrade.same_version and "v2 → v10" in upgrade.note
    with pytest.raises(DuplicateSubmission, match="arXiv v10 is already published"):
        compare_main(v10, [v10], 10)
    with pytest.raises(DuplicateSubmission, match="already published"):
        compare_main(doi, [doi], None)


@pytest.mark.parametrize(("github_login", "staging", "body", "mismatched_body"), [
    ("Reader-One", STAGING, "Submitted by @Reader-One through PaperFlow.", "Submitted anonymously through PaperFlow."),
    (None, ANON_STAGING, "Submitted anonymously through PaperFlow.", "Submitted by @Reader-One through PaperFlow."),
], ids=["github", "anonymous"])
def test_github_app_submission_binding(make_submission, github_login, staging, body, mismatched_body):
    manifest, _ = make_submission(github_login=github_login, staging=staging)
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", body, "open", False, frozenset())
    assert trusted_submitter(pull, "paperflow/library", "paperflow-app[bot]")
    assert not trusted_submitter(replace(pull, author="reader-one"), "paperflow/library", "paperflow-app[bot]")
    verify_submission_binding(pull, manifest)
    verify_submission_binding(replace(pull, head_ref=f"{pull.head_ref}-{staging[-12:]}"), manifest)
    verify_submission_binding(replace(pull, body=f"  {body.swapcase()}\n"), manifest)
    for invalid_body in (mismatched_body, "Submitted by @other through PaperFlow."):
        with pytest.raises(WireError, match="declaration"):
            verify_submission_binding(replace(pull, body=invalid_body), manifest)


def test_low_bandwidth_requests_range_and_full_assets(make_submission, respx_mock):
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'
    manifest, root = make_submission(github_login=None, staging=ANON_STAGING, assets={"assets/plot.svg": svg})
    origin = "https://worker.example"
    base = f"{origin}/internal/staging/staging/{manifest.staging_id}"
    bundle_route = respx_mock.get(base + "/bundle.json").respond(200, content=(root / "bundle.json").read_bytes())
    svg_route = respx_mock.get(base + "/assets/plot.svg").respond(200, content=svg)
    pdf_route = respx_mock.get(base + "/origin.pdf").respond(206, content=PDF[:4096],
                                                             headers={"Content-Range": f"bytes 0-4095/{len(PDF)}"})
    with httpx.Client() as http:
        audit(http, manifest, StagingBundle(http, origin, "fixture-internal", manifest.staging_id), [], skip_network=True)
    assert "range" not in bundle_route.calls.last.request.headers
    assert "range" not in svg_route.calls.last.request.headers
    assert pdf_route.calls.last.request.headers["range"] == "bytes=0-4095"
    assert pdf_route.calls.last.request.headers["x-internal-secret"] == "fixture-internal"


@pytest.mark.parametrize("content_range", ["bytes 0-4095/9000", "bytes 1-4096/6309", "bytes 0-4095/*"])
def test_range_metadata_must_match(make_submission, respx_mock, retry_sleeps, content_range):
    manifest, _ = make_submission()
    path = f"https://worker.example/internal/staging/staging/{manifest.staging_id}/origin.pdf"
    route = respx_mock.get(path).respond(206, content=PDF[:4096], headers={"Content-Range": content_range})
    with httpx.Client() as http, pytest.raises(WireError, match="Content-Range"):
        StagingBundle(http, "https://worker.example", "test", manifest.staging_id).read(manifest.files[1], False)
    assert route.call_count == 1 and retry_sleeps == []


def test_staging_retries_transient_reads(make_submission, respx_mock, retry_sleeps):
    manifest, _ = make_submission()
    origin = "https://worker.example"
    path = f"{origin}/internal/staging/staging/{manifest.staging_id}/origin.pdf"
    route = respx_mock.get(path).mock(side_effect=[
        httpx.ConnectError("temporary"),
        httpx.Response(429, headers={"Retry-After": "22"}),
        httpx.Response(503),
        httpx.Response(200, content=PDF),
    ])
    with httpx.Client() as http:
        assert StagingBundle(http, origin, "test", manifest.staging_id).read(manifest.files[1], True) == PDF
    assert route.call_count == 4 and retry_sleeps == [5, 22, 30]
    assert all(call.request.headers["x-internal-secret"] == "test" for call in route.calls)


@pytest.mark.parametrize(("response", "error", "message"), [
    (httpx.Response(401, headers={"Retry-After": "30"}), StagingUnavailable, "HTTP 401"),
    (httpx.Response(403, headers={"Retry-After": "30"}), StagingUnavailable, "HTTP 403"),
    (httpx.Response(404), WireError, "not found"),
    (httpx.Response(200, content=PDF[:-1]), WireError, "wrong byte length"),
])
def test_staging_permanent_errors_do_not_retry(make_submission, respx_mock, retry_sleeps, response, error, message):
    manifest, _ = make_submission()
    origin = "https://worker.example"
    route = respx_mock.get(f"{origin}/internal/staging/staging/{manifest.staging_id}/origin.pdf").mock(
        return_value=response,
    )
    with httpx.Client() as http, pytest.raises(error, match=message) as exc:
        StagingBundle(http, origin, "test", manifest.staging_id).read(manifest.files[1], True)
    assert type(exc.value) is error
    assert route.call_count == 1 and retry_sleeps == []


def test_wire_identity_and_preview_token(make_submission):
    assert slug_for("arxiv:math.AG/0601001") == "arxiv_math.ag__0601001"
    assert slug_for("doi:10.1234/example") == "doi_68b8f7c42b3c20b5"
    assert version_number("v10") > version_number("v2")
    assert sign_preview_token(17, 1900000000, "test") == (
        "1900000000.454482a01a099456ff9a66fdee97cee5b303f17e6264768ea4bcff58f4880a89"
    )
    token = sign_preview_token(17, 1900000000, "test")
    assert verify_preview_token(17, token, "test", now=1900000000)
    assert not verify_preview_token(18, token, "test", now=1900000000)
    assert not verify_preview_token(17, token, "test", now=1900000001)
    manifest, _ = make_submission()
    index = PreviewIndex.for_manifest(manifest, HEAD)
    assert set(index.files) == {"bundle.json", "origin.pdf"}


def test_audit_both_svg_href_namespaces(make_submission):
    svg = b'''
       <svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
         <image href="https://example.org/tracking.png" xlink:href="assets/local.png"/>
       </svg>'''
    manifest, root = make_submission(assets={"assets/plot.svg": svg, "assets/local.png": PNG})
    with pytest.raises(WireError, match="Image reference"):
        offline(manifest, root)


def test_literal_prompt_text_is_not_executable_markup(make_submission):
    tokens = "The model emits <video>, <audio>, <input>, <object>, <source>, <template>, <eos>, and <think>."

    def mutate(bundle):
        bundle["blocks"][0].update(
            en_text=tokens, en_plain=tokens, draft_zh=tokens, polished_zh=tokens,
        )
        bundle["paper"].update(abstract_en=tokens, overview={"core_method": tokens})

    manifest, root = make_submission(mutate=mutate)
    assert offline(manifest, root)["translated_blocks"] == 1


def set_paper_markdown(bundle, field, source):
    if field == "blog_md":
        bundle["paper"]["blog_md"] = source
    else:
        bundle["paper"]["insight"] = {"insights": [{"body_md": source}]}


@pytest.mark.parametrize("field", ["blog_md", "body_md"])
@pytest.mark.parametrize("source", [
    "The glossary uses `<think>`, `<eos>`, and `std::vector<int>` as literal tokens.",
    "A sequence can contain ``<input>`<object>`` inside a code span.",
    "```xml\n<video>\n<source/>\n</video>\n```",
    "~~~~html\n<template><input></template>\n~~~~",
    "> ```html\n> <object></object>\n> ```",
])
def test_markdown_ignores_literal_markup_in_code(make_submission, field, source):
    manifest, root = make_submission(mutate=lambda bundle: set_paper_markdown(bundle, field, source))
    assert offline(manifest, root)["translated_blocks"] == 1


@pytest.mark.parametrize("field", ["blog_md", "body_md"])
@pytest.mark.parametrize("source", [
    "Here is `<think>` as code. <input> is raw HTML.",
    "```xml\n<video>\n```\n\n<object></object>",
    "A plain <div> with a raw <input> tag.</div>",
    "<div>\n```html\n<input>\n```\n</div>",
])
def test_markdown_still_rejects_active_raw_html(make_submission, field, source):
    manifest, root = make_submission(mutate=lambda bundle: set_paper_markdown(bundle, field, source))
    with pytest.raises(WireError, match="Disallowed HTML"):
        offline(manifest, root)


def test_html_placeholders_still_require_allowed_tags(make_submission):
    def mutate(bundle):
        bundle["blocks"][0]["placeholders"] = [
            {"id": "token", "kind": "inline_html", "raw_html": "<think></think>"},
        ]

    manifest, root = make_submission(mutate=mutate)
    with pytest.raises(WireError, match="Disallowed HTML"):
        offline(manifest, root)


@pytest.mark.parametrize("path", ["assets/logo.ico", "assets/../unsafe.png", "assets/a..b.png", "../origin.pdf"])
def test_manifest_forbids_bad_extensions_and_traversal(path):
    from scripts.common import ManifestFile

    with pytest.raises(ValueError):
        ManifestFile(path=path, size=20, sha256="a" * 64, content_type="image/png")


def test_manifest_rejects_invalid_json_and_duplicate_keys():
    with pytest.raises(WireError, match="ambiguous"):
        Manifest.read('{"tags": [], "tags": ["foundation"]}')


@pytest.mark.parametrize("change", [
    "disjoint", "same_slug", "same_arxiv", "same_doi", "workflow", "truncated", "transient",
])
@pytest.mark.parametrize("advance_before_audit", [False, True])
def test_full_ci_checks_main_and_writes_index_before_success(
    make_submission, mock_main_advance, monkeypatch, tmp_path, change, advance_before_audit,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from scripts import pr_gate
    from tests.conftest import ADVANCED_MAIN

    manifest, root = make_submission(github_login=None, staging=ANON_STAGING, doi="10.1234/test")
    compare = mock_main_advance(change, manifest)
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted anonymously through PaperFlow.", "open", False, frozenset())
    operations = []
    github = Mock(
        repo="paperflow/library",
        **{"pull.return_value": pull, "start_gate.return_value": 759,
           "submission.return_value": SimpleNamespace(manifest=manifest), "collisions.return_value": []},
    )
    github.main_head.side_effect = [ADVANCED_MAIN if advance_before_audit else HEAD, ADVANCED_MAIN]
    github.assert_open_head = Mock(return_value=pull)
    github.finish_gate.side_effect = lambda *args: operations.append("check")
    storage = Mock()
    storage.put_object.side_effect = lambda *args, **kwargs: operations.append("preview")
    output = tmp_path / "github-output"
    settings = {
        "PR_NUMBER": "17", "PR_HEAD_SHA": HEAD, "SUBMISSION_APP_LOGIN": "paperflow-app[bot]",
        "PREVIEW_HMAC_SECRET": "test-hmac", "PUBLIC_SITE_ORIGIN": "https://read.example",
        "GITHUB_OUTPUT": str(output),
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(pr_gate.GitHub, "from_env", lambda _http: github)
    monkeypatch.setattr(pr_gate.S3Client, "from_env", lambda _http, _scope: storage)
    monkeypatch.setattr(pr_gate, "checkout_sha", lambda _: HEAD)
    monkeypatch.setattr(pr_gate.StagingBundle, "from_env", lambda *_: LocalBundle(root))
    monkeypatch.setattr(pr_gate, "verify_identity", lambda *_: SimpleNamespace(
        title_similarity=0.98, author_similarity=1.0, arxiv_version=2,
    ))
    with httpx.Client() as http:
        github.main_advance_is_disjoint.side_effect = pr_gate.GitHub(http, github.repo, "fixture").main_advance_is_disjoint
        assert pr_gate.run_ci(http, tmp_path) == (0 if change == "disjoint" else 1)
    assert compare.called
    args = github.finish_gate.call_args.args
    if change != "disjoint":
        assert operations == ["check"]
        assert args[:2] == (759, "action_required")
        assert args[-1]["status"] == "retry"
        reason = "GitHub API returned HTTP 502" if change == "transient" else "rerun against current main"
        assert reason in args[-1]["reason"]
        assert output.read_text() == "gate=retry\n"
        return
    assert operations == ["preview", "check"]
    github.start_gate.assert_called_once_with(pull)
    assert args[:2] == (759, "success")
    assert args[-1]["head_sha"] == HEAD
    assert args[-1]["main_sha"] == HEAD
    assert args[-1]["staging_id"] == ANON_STAGING
    index = json.loads(storage.put_object.call_args.args[-1])
    assert index["head_sha"] == HEAD
    assert index["staging_id"] == ANON_STAGING
    assert set(index["files"]) == {"bundle.json", "origin.pdf"}
    comment = github.comment.call_args.args[-1]
    assert "?preview_pr=17&preview_token=" in comment
    assert "@None" not in comment
    assert output.read_text() == "gate=passed\n"


@pytest.mark.parametrize(("key", "version", "old_version", "reason"), [
    ("arxiv:2501.12948", 2, 2, "arXiv v2 is already published in the library"),
    ("arxiv:2501.12948", 2, 3, "arXiv version downgrade from v3 to v2"),
    ("doi:10.1234/test", None, None, "This paper is already published in the library"),
], ids=["same-arxiv-version", "downgrade", "same-doi"])
@pytest.mark.parametrize("outcome", ["closed", "close-response-lost", "main-advanced"])
def test_duplicate_ci_fails_gate_and_closes_only_for_current_main(
    make_submission, monkeypatch, tmp_path, key, version, old_version, reason, outcome,
):
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    from scripts import pr_gate
    from tests.conftest import ADVANCED_MAIN

    manifest, root = make_submission(key=key, version=f"v{version}" if version else None)
    existing, _ = make_submission(key=key, version=f"v{old_version}" if old_version else None, staging=None)
    pull = Pull(17, HEAD, "main", "paperflow/library", f"submit/{manifest.slug}-{manifest.revision}",
                "paperflow-app[bot]", "Bot", "Submitted by @Reader-One through PaperFlow.", "open", False, frozenset())
    failed_pull = replace(pull, labels=frozenset({"gate:failed"}))
    github = Mock(spec=pr_gate.GitHub, repo=pull.head_repo)
    github.pull.return_value = pull
    github.start_gate.return_value = 759
    github.submission.return_value = SimpleNamespace(manifest=manifest)
    github.main_head.side_effect = [HEAD, ADVANCED_MAIN if outcome == "main-advanced" else HEAD]
    github.main_advance_is_disjoint.side_effect = [True, outcome != "main-advanced"]
    github.assert_open_head.side_effect = [pull, failed_pull]
    github.close_pull.return_value = True
    if outcome == "close-response-lost":
        github.close_pull.side_effect = Superseded("PR already closed")
    storage = Mock()
    output = tmp_path / "github-output"
    monkeypatch.setenv("PR_NUMBER", "17")
    monkeypatch.setenv("PR_HEAD_SHA", HEAD)
    monkeypatch.setenv("SUBMISSION_APP_LOGIN", pull.author)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(pr_gate.GitHub, "from_env", lambda _: github)
    monkeypatch.setattr(pr_gate.S3Client, "from_env", lambda *_: storage)
    monkeypatch.setattr(pr_gate.StagingBundle, "from_env", lambda *_: LocalBundle(root))
    monkeypatch.setattr(pr_gate, "checkout_sha", lambda _: HEAD)
    monkeypatch.setattr(pr_gate, "load_manifests", lambda _: [existing])
    monkeypatch.setattr(pr_gate, "verify_identity", lambda *_: SimpleNamespace(arxiv_version=version))

    with httpx.Client() as http:
        assert pr_gate.run_ci(http, tmp_path) == 1

    storage.put_object.assert_not_called()
    github.collisions.assert_not_called()
    check, conclusion, _, result = github.finish_gate.call_args.args
    assert check == 759 and result["head_sha"] == HEAD and result["staging_id"] == manifest.staging_id
    if outcome == "main-advanced":
        assert conclusion == "action_required" and result["status"] == "retry"
        assert output.read_text() == "gate=retry\n"
        github.close_pull.assert_not_called()
        return
    assert conclusion == "failure" and result["status"] == "failed"
    assert output.read_text() == "gate=failed\n"
    assert reason in result["reason"] and "This PR will be closed automatically." in result["reason"]
    comment = github.comment.call_args
    assert "Layer 1 · Failed" in comment.args[-1] and result["reason"] in comment.args[-1]
    assert github.mock_calls[-4:] == [
        call.comment(*comment.args),
        call.replace_labels(pull, pr_gate.GATE_LABELS, ("gate:failed",)),
        call.assert_open_head(pull),
        call.close_pull(failed_pull),
    ]
