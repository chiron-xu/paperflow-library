# Self-Hosting a PaperFlow Community Library

Fork `chiron-xu/paperflow-library` to run an independent public or team-private PaperFlow catalog. Point local PaperFlow's **Custom community source** to your CDN URL ending in `/published` (reading `<source>/catalog.json` and `<source>/<slug>/<revision>/bundle.json`).

## 1. Storage &amp; Gateway Setup

1. Deploy the companion PaperFlow submission gateway (`infra/gateway-worker/` in `chiron-xu/paperflow`) with a dedicated GitHub App installed only on your library repository.
2. Create two S3-compatible buckets (Cloudflare R2 recommended):
   - Public CDN bucket (`nowlab-paperflow`) with a custom domain (`paperflow-cdn.nowlab.app`), CORS allowing `Range`, `If-None-Match`, `Origin` and exposing `Accept-Ranges`, `Content-Length`, `Content-Range`, `ETag`, and `r2.dev` disabled.
   - Private staging bucket (`nowlab-paperflow-staging`) with a 5-day lifecycle expiration rule on `staging/` and `preview-index/` (exceeding the 72-hour preview token TTL).
3. Configure one Cloudflare Cache Rule (`[paperflow] Cache JSON on paperflow-cdn`) with `respect_origin`. `scripts/publish.py` writes `public, max-age=300, stale-while-revalidate=600` on `published/catalog.json` and `public, max-age=31536000, immutable` on versioned edition objects.

## 2. Repository Variables, Secrets &amp; Labels

Create these six labels: `gate:passed`, `gate:failed`, `ai-review:pass`, `ai-review:needs-human`, `ai-review:reject`, and `ai-review:done`. Protect `main` from direct pushes, require the `gate` check run from GitHub Actions, require up-to-date branches, and enable squash merge.

| Setting | Type | Purpose |
| --- | --- | --- |
| `SUBMISSION_APP_LOGIN` | Variable | Submission GitHub App login, e.g. `paperflow-submissions[bot]` |
| `WORKER_ORIGIN` | Variable | Gateway Worker origin, e.g. `https://paperflow-api.nowlab.app` |
| `PUBLIC_SITE_ORIGIN` | Variable | Public reader origin, e.g. `https://paperflow.nowlab.app` |
| `S3_ENDPOINT` | Variable | R2 S3 API endpoint (`https://<ACCOUNT_ID>.r2.cloudflarestorage.com`) |
| `S3_REGION` | Variable | S3 signing region (`auto` for R2) |
| `STAGING_BUCKET`, `PUBLIC_BUCKET` | Variable | Optional bucket names (default `nowlab-paperflow-staging`, `nowlab-paperflow`) |
| `WORKER_INTERNAL_SECRET`, `PREVIEW_HMAC_SECRET` | Secret | Shared secrets matching the Gateway Worker |
| `PREVIEW_S3_*`, `CLEANUP_S3_*`, `PUBLISH_S3_*`, `GC_S3_*` | Secret | Bucket-scoped `ACCESS_KEY_ID` &amp; `SECRET_ACCESS_KEY` per job role |
| `REVIEW_LLM_BASE_URL`, `REVIEW_LLM_MODEL`, `REVIEW_LLM_API_KEY` | Secret | Optional OpenAI-compatible Chat Completions provider for Layer 2 review |
| `AUTO_MERGE_ENABLED`, `AUTO_MERGE_GITHUB_TOKEN` | Var / Secret | Opt-in auto-merge (defaults to `false`; requires separate merge token in Actions so push/close workflows fire) |

## 3. Zero-Cost Layer 2 AI Review with Cloudflare Workers AI

The Layer 2 workflow works out of the box with Cloudflare Workers AI's OpenAI-compatible API (10,000 free Neurons/day on Workers Free):

```text
REVIEW_LLM_BASE_URL=https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1
REVIEW_LLM_API_KEY=<Workers AI Read token>
REVIEW_LLM_MODEL=@cf/meta/llama-3.3-70b-instruct-fp8-fast
```

Cloudflare also lists `@cf/qwen/qwen3.8-27b` as an alternative text-generation model.

## 4. Optional Low-Traffic External Poller (Devbox / Local)

If you prefer running Layer 2 review outside GitHub Actions:

```bash
uv sync --locked --python 3.12
uv run python -m scripts.ai_pr_reviewer --repo chiron-xu/paperflow-library --poll
```

Polling defaults to 300 seconds and reuses GitHub ETags (`304 Not Modified` does not consume GitHub's primary rate limit). Pass `--proxy socks5://127.0.0.1:1080` or set `REVIEW_GITHUB_PROXY` to route GitHub and Worker requests through an explicit proxy while keeping model calls direct.
