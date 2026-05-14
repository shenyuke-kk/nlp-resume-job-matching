# JobGraph-RAG：中文简历结构化解析与岗位智能匹配系统

## 一、项目简介

本项目面向中文 NLP / 算法岗位求职场景，构建了一个中文简历结构化解析与岗位智能匹配系统。系统基于真实中文简历 NER 数据集训练 CRF 模型，实现姓名、学历、组织机构、专业、职称等简历结构化实体抽取，并结合技能词典匹配、岗位 JD 技能需求分析、TF-IDF 语义相似度匹配、多维度匹配评分和 Markdown 报告生成，最终通过 Streamlit 提供可视化展示页面。

当前版本重点实现“简历结构化解析 + 岗位匹配分析”的完整 NLP 应用闭环。系统不仅能够抽取简历中的结构化信息，还可以分析候选人与岗位 JD 之间的技能匹配情况、缺失技能、项目经历基础和整体语义相似度，并自动生成岗位匹配分析报告。

项目当前尚未真正接入 DeepKE、Neo4j 和完整 RAG / GraphRAG 流程，相关模块作为后续扩展方向。

---

## 二、核心功能

- 中文简历文本读取
- 岗位 JD 文本读取
- 真实中文简历 NER 数据集导入
- BIO 格式数据处理
- LogisticRegression / LinearSVC / CRF 三种 NER baseline 对比
- Entity-level Precision / Recall / F1 评估
- CRF 简历结构化实体抽取
- 技能与项目关键词抽取
- 岗位 JD 技能需求分析
- 基于 TF-IDF 的轻量语义相似度匹配
- 简历与岗位 JD 多维度匹配度计算
- 缺失技能分析
- 自动生成 Markdown 岗位匹配分析报告
- Streamlit 可视化页面展示
- 技能同义词归一化，支持将 NER / 命名实体识别、LoRA / 模型微调、Neo4j / 知识图谱等表达统一为标准技能名
- 支持一份简历与多个岗位 JD 批量匹配
- 自动生成岗位推荐排行榜
- 支持 JSON / CSV / Markdown 三种批量匹配结果输出

---

## 三、项目技术路线

```text
真实中文简历 NER 数据集
        ↓
BIO 数据读取与处理
        ↓
NER Baseline 实验
LogisticRegression / LinearSVC / CRF
        ↓
Entity-level Precision / Recall / F1 评估
        ↓
CRF 模型保存
        ↓
简历结构化实体抽取
        ↓
技能 / 项目规则抽取
        ↓
TF-IDF 语义相似度匹配
        ↓
多维度岗位匹配评分
技能匹配分 + 语义相似度分 + 结构信息分 + 项目经历分
        ↓
缺失技能分析
        ↓
Markdown 报告生成
        ↓
Streamlit 可视化展示
```

---

## 四、数据集说明

本项目使用 ModelScope `iic/resume_ner` 中文简历命名实体识别数据集进行实验。

数据集规模如下：

| 数据集 | 样本数 |
|---|---:|
| 训练集 | 3821 |
| 验证集 | 463 |
| 测试集 | 477 |

实体类型包括：

| 标签 | 含义 |
|---|---|
| NAME | 姓名 |
| CONT | 国籍 |
| EDU | 教育背景 |
| LOC | 地名 |
| ORG | 组织机构 |
| PRO | 专业 |
| RACE | 民族 |
| TITLE | 职称 |

数据格式为 CoNLL / BIO 格式，例如：

```text
高 B-NAME
勇 I-NAME
： O
男 O
， O
中 B-CONT
国 I-CONT
国 I-CONT
籍 I-CONT
```

---

## 五、NER 模型实验

本项目实现了 LogisticRegression、LinearSVC 和 CRF 三种 NER baseline，并在真实中文简历 NER 测试集上进行 Entity-level 评估。

| 方法 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.2933 | 0.6061 | 0.3953 | 988 | 2381 | 642 |
| LinearSVC | 0.5341 | 0.7840 | 0.6353 | 1278 | 1115 | 352 |
| CRF | 0.9426 | 0.9374 | 0.9400 | 1528 | 93 | 102 |

实验结果表明：

1. LogisticRegression 可以作为基础字符级分类模型，但缺少序列约束，实体边界识别效果较弱。
2. LinearSVC 在高维稀疏字符特征下优于 LogisticRegression，Entity-level F1 有明显提升。
3. CRF 能够建模 BIO 标签之间的转移关系，显著提升实体边界识别能力，最终 Entity-level F1 达到 0.94。

---

## 六、岗位匹配评分机制

系统综合以下四类分数计算最终匹配度：

| 分数类型 | 说明 |
|---|---|
| 技能匹配分 | 根据简历技能与岗位 JD 技能需求的重合程度计算 |
| 语义相似度分 | 使用字符级 TF-IDF + 余弦相似度计算简历与岗位 JD 的整体文本相似度 |
| 结构信息分 | 根据 CRF 抽取出的学历、学校、专业、职称等结构化信息计算 |
| 项目经历分 | 根据简历中识别出的项目经历数量和相关性计算 |

综合评分示例：

```text
final_score =
0.45 × skill_score
+ 0.30 × semantic_score
+ 0.15 × structure_score
+ 0.10 × project_score
```

该评分机制相比单纯关键词匹配更加全面，能够同时考虑技能重合、语义相关性、简历结构完整度和项目实践基础。

---

## 七、系统输出内容

系统支持输出以下结果：

- 综合匹配分
- 技能匹配分
- 语义相似度分
- 简历结构信息分
- 项目经历分
- 匹配等级
- 已匹配技能
- 缺失技能
- 简历额外技能
- 识别到的项目经历
- CRF 简历结构化抽取结果
- Markdown 岗位匹配分析报告
- JSON 结构化结果

示例输出：

```json
{
  "final_score": 65.8,
  "skill_score": 60.0,
  "semantic_score": 58.5,
  "structure_score": 85.0,
  "project_score": 90.0,
  "match_level": "中等匹配",
  "matched_skills": [
    "NLP",
    "PyTorch",
    "RAG",
    "Transformers",
    "命名实体识别",
    "文本分类"
  ],
  "missing_skills": [
    "大模型微调",
    "知识图谱",
    "语义匹配",
    "问答系统"
  ]
}
```

---

## 八、项目结构

```text
jobgraph_app/
├── app/
│   └── web_demo.py                      # Streamlit 可视化页面
│
├── assets/
│   └── demo.png                         # 页面截图
│
├── data/
│   ├── raw/                             # 原始简历和单岗位 JD
│   ├── jobs/                            # 多岗位 JD 文本文件
│   ├── label_raw/                       # 自定义 NER 标注样本
│   ├── processed/                       # 自定义 BIO 数据
│   └── processed_resume_ner/            # 真实 resume_ner BIO 数据
│
├── outputs/                             # 模型、评估结果、报告输出
│
├── src/
│   ├── inspect_resume_ner_dataset.py    # 检查真实数据格式
│   ├── import_resume_ner_dataset.py     # 导入真实 resume_ner 数据集
│
│   ├── train_sklearn_ner_resume.py      # LogisticRegression NER 实验
│   ├── train_sklearn_ner_resume_svc.py  # LinearSVC NER 实验
│   ├── train_crf_ner_resume.py          # CRF NER 实验
│   ├── compare_resume_ner_results.py    # 真实 NER 实验对比
│
│   ├── predict_crf_resume_ner.py        # CRF 简历实体识别 Demo
│   ├── resume_crf_extractor.py          # CRF 简历结构化抽取模块
│
│   ├── entity_extractor.py              # 技能 / 项目规则抽取
│   ├── skill_normalizer.py              # 技能同义词归一化
│   ├── semantic_matcher.py              # TF-IDF 语义相似度匹配
│   ├── matcher.py                       # 基础岗位匹配模块
│   ├── enhanced_matcher.py              # 增强版岗位匹配模块
│   ├── batch_matcher.py                 # 多岗位批量匹配与排行榜生成
│
│   ├── enhanced_report_generator.py     # 增强版报告生成
│   └── main_pipeline.py                 # 一键运行主流程
│
└── README.md
```

---

## 九、环境配置

建议使用 Python 3.10。

```bash
conda create -n nlp_job_graphrag python=3.10 -y
conda activate nlp_job_graphrag
```

安装依赖：

```bash
conda install numpy pandas scikit-learn tqdm -y
pip install sklearn-crfsuite
pip install streamlit
```

如果 pip 下载较慢，可以使用镜像源：

```bash
pip install sklearn-crfsuite -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
pip install streamlit -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

---

## 十、运行方式

### 1. 导入真实中文简历 NER 数据集

```bash
cd src
python inspect_resume_ner_dataset.py
python import_resume_ner_dataset.py
```

### 2. 训练 NER baseline

LogisticRegression：

```bash
python train_sklearn_ner_resume.py
```

LinearSVC：

```bash
python train_sklearn_ner_resume_svc.py
```

CRF：

```bash
python train_crf_ner_resume.py
```

### 3. 生成实验对比表

```bash
python compare_resume_ner_results.py
```

### 4. 运行 CRF 简历实体识别 Demo

```bash
python predict_crf_resume_ner.py
```

### 5. 运行一键匹配流程

```bash
python main_pipeline.py
```

### 6. 启动 Streamlit 页面

回到 `jobgraph_app` 根目录：

```bash
streamlit run app/web_demo.py
```

如果 `streamlit` 命令不可用，可以使用：

```bash
python -m streamlit run app/web_demo.py
```

浏览器访问：

```text
http://localhost:8501
```

### 7.多岗位批量匹配

```bash
python batch_matcher.py
```

输出文件：

```text
outputs/batch_match_results.json
outputs/batch_match_ranking.csv
outputs/batch_match_report.md
```

---

## 十一、Streamlit 页面

页面支持输入简历文本和岗位 JD，并展示：

- 综合匹配分
- 技能匹配分
- 语义相似度分
- 结构信息分
- 匹配等级
- 已匹配技能
- 缺失技能
- 简历结构化实体
- Markdown 分析报告
- JSON 结构化结果

页面截图可放在：

```text
assets/demo.png
```

并在 README 中展示：

```markdown
![demo](assets/demo.png)
```

---

## 十二、项目亮点

- 使用真实中文简历 NER 数据集进行实验，而不是只使用自造样本。
- 完成 LogisticRegression、LinearSVC、CRF 三种 NER baseline，并进行 Entity-level Precision / Recall / F1 对比。
- CRF 模型通过建模 BIO 标签转移关系，将 Entity-level F1 提升至 0.94。
- 将 CRF 简历结构化抽取结果接入岗位匹配系统，而不是停留在单一 NER 模型实验。
- 引入字符级 TF-IDF 语义相似度作为轻量语义匹配 baseline，缓解单纯关键词匹配无法覆盖同义表达的问题。
- 综合技能匹配分、语义相似度分、简历结构信息分和项目经历分，构建多维度岗位匹配评分机制。
- 支持自动生成 Markdown 岗位匹配分析报告，并通过 Streamlit 页面进行可视化展示。
- 设计技能归一化模块，将岗位 JD 和简历中的同义技能表达映射为统一标准技能名，减少因表达差异导致的误判。
- 支持多岗位批量匹配，能够对多个岗位 JD 进行综合评分排序，并生成岗位推荐排行榜。

---

## 十三、当前限制

- 当前技能、项目抽取主要依赖规则词典，尚未训练专门的 SKILL / PROJECT / TOOL 实体识别模型。
- 当前语义匹配采用 TF-IDF 作为轻量 baseline，尚未接入 BGE / Sentence-BERT 等深度语义向量模型。
- 当前多岗位批量匹配主要基于本地 `data/jobs/` 目录中的岗位 JD 文本文件，暂未支持前端页面动态上传多个岗位文件。
- 当前项目尚未真正接入 DeepKE、Neo4j 和完整 RAG / GraphRAG 流程。

---

## 十四、后续优化方向

- 扩展招聘领域实体标签，增加 SKILL、PROJECT、TOOL 等类型。
- 引入 BERT-CRF 或 GlobalPointer，进一步提升语义建模能力。
- 引入 BGE / Sentence-BERT 向量模型，实现更强的语义匹配。
- 支持在 Streamlit 页面中上传多个岗位 JD 文件，并动态生成岗位推荐排行榜。
- 构建 Neo4j 知识图谱，实现候选人、技能、项目、岗位之间的关系建模。
- 接入 RAG / GraphRAG，实现可解释岗位问答和简历优化建议生成。
- 支持 PDF / Word 简历文件上传解析。

---

## 十五、简历项目描述

可用于简历：

> **中文简历结构化解析与岗位智能匹配系统**  
> 基于真实中文简历 NER 数据集构建简历结构化解析与岗位匹配系统，完成 BIO 数据处理、特征工程、LogisticRegression、LinearSVC、CRF 三种 NER baseline 训练与实体级评估，其中 CRF 模型 Entity-level F1 达到 0.94。系统进一步结合技能词典匹配、TF-IDF 语义相似度、多维度评分机制和岗位 JD 分析，实现简历结构化抽取、岗位匹配度计算、缺失技能分析和 Markdown 报告生成，并使用 Streamlit 搭建可视化 Demo。