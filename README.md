<div align="center">
  <br />
  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/logo-light.svg" />
      <img src=".github/assets/logo-light.svg" alt="PaperFlow Library" width="316" />
    </picture>
  </a>

  <h3>一篇好论文，没必要让全网各花一遍 Token 重翻。</h3>

  <p>
    <a href="https://paperflow.nowlab.app">paperflow.nowlab.app</a> 的公开双语论文索引库 — 完整公式、原图与双语对照 PDF，合并即上线。
  </p>

  <p>
    <a href="https://paperflow.nowlab.app"><img src="https://img.shields.io/badge/免登录在线读-paperflow.nowlab.app-B35442?style=flat-square&labelColor=23201D" alt="在线阅读" /></a>
    <a href="https://github.com/chiron-xu/paperflow-library/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/chiron-xu/paperflow-library/ci.yml?branch=main&style=flat-square&label=Tooling_CI&labelColor=23201D" alt="Tooling CI" /></a>
    <a href="https://github.com/chiron-xu/paperflow-library/issues/new?template=paper_request.yml"><img src="https://img.shields.io/badge/点单论文-提_Issue-4A453F?style=flat-square&labelColor=23201D" alt="点单论文" /></a>
    <a href="https://github.com/chiron-xu/paperflow"><img src="https://img.shields.io/badge/阅读器主仓-chiron-xu%2Fpaperflow-5C5751?style=flat-square&labelColor=23201D" alt="主仓" /></a>
  </p>

  <p>
    <strong><a href="https://paperflow.nowlab.app">打开在线书库 ↗</a></strong> &nbsp;·&nbsp;
    <a href="https://github.com/chiron-xu/paperflow-library/issues/new?template=paper_request.yml">论文点单</a> &nbsp;·&nbsp;
    <a href="#怎么一起共建">一键投稿</a> &nbsp;·&nbsp;
    <a href="./docs/self-hosting.md">自建私有源</a>
  </p>

  <br />

  <a href="https://paperflow.nowlab.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/hero-dark.webp" />
      <source media="(prefers-color-scheme: light)" srcset=".github/assets/hero-light.webp" />
      <img src=".github/assets/hero-light.webp" alt="paperflow.nowlab.app 社区双语论文书库" width="100%" />
    </picture>
  </a>

  <sub>每条合并进 <code>main</code> 的清单都会自动同步到 Cloudflare R2，几秒后就能在 <a href="https://paperflow.nowlab.app">paperflow.nowlab.app</a> 直接读。</sub>
</div>

<br />

## 已收录论文（点开即读）

| 论文 | 年份 | arXiv | 入口 |
| :--- | :---: | :---: | :--- |
| **DeepSeek-V4**：百万上下文混合注意力与 mHC | 2026 | [`2606.19348`](https://arxiv.org/abs/2606.19348) | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2606.19348) |
| **DeepSeek-V3.2**：开源大模型新基线 | 2025 | [`2512.02556`](https://arxiv.org/abs/2512.02556) | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2512.02556) |
| **DeepSeek-R1**：强化学习激发推理能力 | 2025 | [`2501.12948`](https://arxiv.org/abs/2501.12948) | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2501.12948) |
| **DeepSeek-V3 技术报告** | 2024 | [`2412.19437`](https://arxiv.org/abs/2412.19437) | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2412.19437) |
| **DeepSeekMoE**：极致专家专门化 | 2024 | [`2401.06066`](https://arxiv.org/abs/2401.06066) | [**打开精读 ↗**](https://paperflow.nowlab.app/?paper=arxiv_2401.06066) |

<br />

## 怎么一起共建

Git 里只存轻量的 `papers/<canonical_key>/manifest.json`（含 SHA-256 哈希），重型双语包、插图和双语 PDF 都在 Cloudflare R2 上，克隆仓库永远轻快。

- **自己翻好了想分享**：在 [本地 PaperFlow](https://github.com/chiron-xu/paperflow) 解析完公开 arXiv / DOI 论文，点一下 **分享至社区** 即可自动上传并提 PR，不用手写任何 JSON。
- **想看哪篇懒得自己翻**：去提一个 [论文点单 Issue](https://github.com/chiron-xu/paperflow-library/issues/new?template=paper_request.yml) 扔个 arXiv 链接就行。

PR 提交后会自动跑两道关：**硬门禁**（核对 arXiv 元数据、SHA-256 哈希、脱敏防私密内容泄露，并生成限时在线预览链接）+ **Workers AI 质检**（查译文、公式与结构完整度），合并即自动发版上线。

<br />

---

<div align="center">
  <a href="https://github.com/chiron-xu/paperflow">PaperFlow 主仓</a> &nbsp;·&nbsp;
  <a href="./docs/self-hosting.md">私有源部署</a> &nbsp;·&nbsp;
  <a href="./.github/CONTRIBUTING.md">贡献指南</a> &nbsp;·&nbsp;
  <a href="./.github/SECURITY.md">安全与隐私</a> &nbsp;·&nbsp;
  <a href="./LICENSE">协议</a>
</div>
