# 交给负责上传的 AI

把 `D:\1当桌面用\给muse用` 里的项目文档传到用户自己的 GitHub。不要改写这些文档的实验口径。

## 仓库文案

- 名称：`cn-geo-framework`
- 简介：中文 GEO 的实验流程和训练入口。本轮只定义改写技能，不训练模型。
- 可见性：私有。用户没有说要公开。
- 说明文件：使用已经写好的 `README.md`，不要另写一版介绍。

## 上传这些文件

```text
README.md
GITHUB-UPLOAD.md
GEO-our-experiment.md
GEO-training-framework.md
GEO-experiment-flow.svg
GEO-training-flow.svg
GEO-codex-prompt.md
GEO-decisions-8.md
GEO-Claude-brief.md
GEO-base-Gemini.md
GEO-base-GPT.md
GEO-papers-14.md
GEO-mainline.md
GEO-paper-flow.md
GEO-base-framework.md
GEO-skill-and-model.md
GEO-experiment-framework.md
```

## 不要上传

- 任何 PDF，包括论文原文和微信收到的文件
- `.env`、Cookie、密钥、账号和浏览记录
- `data/`、`outputs/`、`node_modules/`
- 下载的 arXiv 临时文件

## 提交说明

```text
Add the Chinese GEO experiment and training framework.

The experiment spec and training gate are the current sources. Earlier drafts stay in the repository for the decision history.
```

上传完成后，返回仓库地址、可见性，以及实际提交了哪些文件。不要把文档已经上传说成实验已经跑完。
