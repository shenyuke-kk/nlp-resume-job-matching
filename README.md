# NLP_JOB_GRAPHRAG

## 一、项目概述

本仓库用于构建中文简历结构化解析与岗位智能匹配系统。当前核心应用位于 `jobgraph_app/` 目录，主要实现了基于真实中文简历 NER 数据集的实体识别实验、CRF 简历结构化抽取、技能与项目规则抽取、岗位匹配评分、缺失技能分析、Markdown 报告生成和 Streamlit 可视化展示。

当前版本重点完成：

- 中文简历结构化实体识别
- 中文简历 NER 模型实验
- 简历与岗位 JD 匹配分析
- 缺失技能分析
- 自动生成岗位匹配报告
- Streamlit 可视化展示

后续计划继续扩展：

- 技能实体识别
- 多岗位批量推荐
- 向量语义匹配
- DeepKE 关系抽取
- Neo4j 知识图谱构建
- RAG / GraphRAG 问答分析

---

## 二、仓库目录结构

```text
NLP_JOB_GRAPHRAG/
├── README.md                     # 当前仓库总览说明
│
├── datasets/                     # 本地数据集目录
│   └── resume_ner/               # ModelScope iic/resume_ner 数据集
│
├── DeepKE/                       # DeepKE 开源项目，当前作为后续扩展参考
│
└── jobgraph_app/                 # 当前核心应用
    ├── README.md                 # 核心应用详细说明
    ├── app/                      # Streamlit 可视化页面
    ├── assets/                   # 页面截图等静态资源
    ├── data/                     # 原始数据、标注数据、处理后数据
    ├── outputs/                  # 模型、评估结果、报告输出
    └── src/                      # 核心代码