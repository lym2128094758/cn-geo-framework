# 中文 GEO 实验与训练框架

候选网页已经给定时，只改一页正文，观察中文回答里的来源引用率、内容贡献率和综合可见度，并单独核验事实有没有被改坏。引擎自己检索时另做记录；没有打开改写后页面的证据，就不把变化算到改写上。

本轮只运行改写技能，不训练模型。

![中文 GEO 框架总览：左侧为正文改写实验，右侧为后续改写模型训练流程](GEO-framework-overview.png)

[查看高清原图](GEO-framework-overview.png) · [下载可编辑的 Draw.io 源图](GEO-framework-overview.drawio)

## 当前进度

框架和口径已经对齐，实验还没有跑。题数、重复次数、引擎和入口都还空着，不能当成已经测出的结果。

## 以哪两篇为准

| 文件 | 作用 |
|---|---|
| [GEO-our-experiment.md](GEO-our-experiment.md) | 实验正文：数据、八个开关、质检、两个实验、三个指标 |
| [GEO-training-framework.md](GEO-training-framework.md) | 训练入口：什么时候才许开训，怎样决定模型能不能用 |

两篇冲突时，以实验正文的实验规则为准，以训练框架的训练规则为准。其余 Markdown 是决策过程和早期草稿，不能覆盖这两篇。

## 文件

```text
.
├─ README.md
├─ GEO-our-experiment.md
├─ GEO-training-framework.md
├─ GEO-experiment-flow.svg
├─ GEO-training-flow.svg
├─ GEO-framework-overview.png
├─ GEO-framework-overview.drawio
├─ GEO-codex-prompt.md
├─ GEO-decisions-8.md
├─ GEO-Claude-brief.md
├─ GEO-base-Gemini.md
├─ GEO-base-GPT.md
├─ GEO-papers-14.md
└─ 早期草稿
   ├─ GEO-mainline.md
   ├─ GEO-paper-flow.md
   ├─ GEO-base-framework.md
   ├─ GEO-skill-and-model.md
   └─ GEO-experiment-framework.md
```

两张 SVG 是 16:9 流程图，可以直接放进幻灯片。`GEO-codex-prompt.md` 是交给写代码的任务说明：先审阅，再按规范写脚本。

## 还没有做

- 采集问题和可核网页
- 把流程写成可续跑的脚本
- 填写开跑登记表
- 跑材料给定实验和自行检索实验
- 训练模型

公开的 CNGEO 仓库只有题目、提示词和脚本，没有训练语料，也不能当作本项目的数据。
