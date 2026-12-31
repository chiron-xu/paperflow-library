# Contributing

Use PaperFlow's community share feature to submit papers through the GitHub App for `chiron-xu/paperflow-library`. Review submitted papers at `https://paperflow.nowlab.app` using the preview link posted on the PR. The submission PR contains only `papers/<slug>/manifest.json`. Keep bundles, PDFs, images, database exports, and credentials out of Git. For tooling changes, open a separate PR with a focused diff and the relevant test results.

## Test locally

```bash
uv sync --python 3.12
uv run pytest -q
uv run python -m scripts.pr_gate --mode local --skip-network \
  --manifest /path/to/arxiv_2501.12948/manifest.json \
  --bundle-dir /path/to/arxiv_2501.12948
```

Place the manifest inside a directory named for its slug. The bundle directory contains the exported files at their listed relative paths. Local mode verifies the complete SHA-256 of every file and compares identities against the manifests in the checkout. Omit `--skip-network` to verify academic metadata live. GitHub checks PR diff confinement, the trusted App declaration, and concurrency between open submissions in CI.

For troubleshooting the hosted submission and preview flow, the `WORKER_ORIGIN` is `https://paperflow-api.nowlab.app`.

If the gate permanently rejects a submission, correct the edition and share again to create fresh staging. If arXiv or Crossref is unavailable, rerun the gate. Existing editions may be revised in the same directory. New editions must retain verified identifiers and cannot downgrade an arXiv version.

## File format

The v1 package contains `bundle.json`, optional `origin.pdf` and `dual.pdf`, and listed files under `assets/`. Assets can be SVG, WebP, PNG, or JPEG. An edition can contain at most 300 files. The per-file limit is 150 MiB and the aggregate limit is 250 MiB.

- Modern arXiv IDs omit the version suffix in the key. Legacy category IDs preserve their canonical spelling in the key. The slug lowercases the ID and replaces its slash with `__`. DOI keys use the lowercase DOI. Their slug uses the first 16 hex digits of its SHA-256.
- The manifest lists each file's `path`, byte `size`, exact `sha256`, and `content_type`. The publisher uses this explicit list for copies.
- The 12-character revision hashes the compact, key-sorted UTF-8 JSON preimage with `bundle_sha256`, `origin_pdf_sha256`, `dual_pdf_sha256`, and sorted `assets`. The bundle digest in this preimage comes from the JSON object with the `revision` field removed. The manifest separately records the exact hash of the final `bundle.json` containing that revision.
- For GitHub-attributed submissions, `contributor.github_login` is the GitHub username, `staging_id` is `<lowercase-login>/<uuidv4>`, and the PR body is `Submitted by @<github_login> through PaperFlow.`
- For anonymous submissions, `contributor.github_login` is `null`, `staging_id` is `_anon/<uuidv4>`, and the PR body is `Submitted anonymously through PaperFlow.`
- PaperFlow exports used for offline validation and the maintainer's prepublished bootstrap may omit `staging_id`.
- The gate recomputes translation coverage from the blocks and requires at least 90%. Across active translated prose, at least 28% of letters must be CJK. The substantial-prose check covers paragraphs, abstracts, and theorems with at least 80 non-whitespace characters in translation and at least 12 Latin words in the original. Contributor rosters are identified by matching the ordered names in both versions and are excluded from the paragraph check. Every substantial block with at least 150 non-whitespace characters must contain CJK text, and at most 5% of substantial blocks may fall below 10% CJK.
- The catalog provides lean card and import metadata. The `published_prefix` is `<slug>/<revision>`. The public R2 community source is `https://paperflow-cdn.nowlab.app/published`. Its `catalog.json` is fresh for five minutes, and versioned editions are immutable. Keep full abstracts and previews in their edition and private staging, respectively.

When you revise the wire format, coordinate changes with the exporter, reader, and gateway. Include a Python-to-Worker test vector for canonical identity, revision, or HMAC changes.
