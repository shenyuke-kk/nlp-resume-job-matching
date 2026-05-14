import json
from pathlib import Path
from unittest import result


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

INPUT_PATH = OUTPUT_DIR / "enhanced_match_result_01.json"
REPORT_PATH = OUTPUT_DIR / "enhanced_match_report_01.md"


def join_list(items):
    if not items:
        return "暂无"

    return "、".join(items)


def generate_report(result):
    final_score = result.get("final_score", 0)
    skill_score = result.get("skill_score", 0)
    semantic_score = result.get("semantic_score", 0)
    structure_score = result.get("structure_score", 0)
    project_score = result.get("project_score", 0)
    match_level = result.get("match_level", "未知")

    matched_skills = result.get("matched_skills", [])
    missing_skills = result.get("missing_skills", [])
    extra_skills = result.get("extra_skills", [])
    resume_projects = result.get("resume_projects", [])

    education = result.get("education", [])
    organizations = result.get("organizations", [])
    majors = result.get("majors", [])
    titles = result.get("titles", [])

    report = f"""# 增强版简历岗位匹配分析报告

## 一、总体匹配结论

当前简历与目标岗位的综合匹配分为：**{final_score} 分**。

匹配等级：**{match_level}**。

其中：

其中：

- 技能匹配分：**{skill_score} 分**
- 语义相似度分：**{semantic_score} 分**
- 简历结构信息分：**{structure_score} 分**
- 项目经历分：**{project_score} 分**

综合来看，当前简历已经具备一定的 NLP 算法岗基础，但仍需要进一步补充岗位 JD 中明确要求、而简历中尚未充分体现的能力。

---

## 二、CRF 简历结构化抽取结果

本系统使用 CRF 模型从简历基本信息中抽取结构化实体。

| 信息类型 | 抽取结果 |
|---|---|
| 学历 | {join_list(education)} |
| 学校 / 组织机构 | {join_list(organizations)} |
| 专业 | {join_list(majors)} |
| 职称 | {join_list(titles)} |

说明：CRF 模型主要用于识别姓名、学历、学校、专业、组织机构、职称等简历结构化信息。

---

## 三、技能匹配分析

### 1. 已匹配技能

{join_list(matched_skills)}

这些技能同时出现在简历和岗位 JD 中，是当前简历与岗位之间的主要匹配点。

### 2. 缺失技能

{join_list(missing_skills)}

这些技能出现在岗位 JD 中，但在当前简历中没有明确体现。建议后续优先补充。

### 3. 简历额外技能

{join_list(extra_skills)}

这些技能虽然没有直接出现在该岗位 JD 中，但仍可以作为简历亮点保留。

---

## 四、项目经历分析

当前简历中识别到的项目包括：

{join_list(resume_projects)}

建议在项目经历中进一步突出以下内容：

1. 项目中使用了哪些 NLP 技术；
2. 是否涉及文本分类、实体识别、语义匹配、RAG、知识图谱等模块；
3. 是否有可量化实验指标，例如 Precision、Recall、F1、Recall@K、MRR；
4. 是否有完整工程流程，例如数据处理、模型训练、评估、部署和可视化。

---

## 五、简历优化建议

### 1. 补充缺失技能

当前岗位要求中缺失较明显的技能包括：

{join_list(missing_skills)}

建议在项目经历或技能栏中补充这些关键词，并最好结合具体实现说明，而不是只写“了解”。

例如：

- 实现基于 CRF 的中文简历 NER 模型，Entity-level F1 达到 0.94；
- 构建简历岗位匹配系统，支持技能抽取、缺失技能分析和结构化报告生成；
- 后续加入 RAG / GraphRAG 模块，实现岗位 JD 与简历内容的语义检索和问答分析。

### 2. 强化项目表达

建议把项目描述从：

> 学习过 NER、文本分类、RAG

改成：

> 基于真实中文简历 NER 数据集完成数据处理、特征工程、CRF 模型训练与实体级评估，并将结构化抽取结果接入岗位匹配系统。

这样更像真实研发经历。

### 3. 增加实验指标

简历中建议写出具体指标，例如：

- LogisticRegression Entity-level F1：0.3953
- LinearSVC Entity-level F1：0.6353
- CRF Entity-level F1：0.9400

这会比单纯写“掌握 NER”更有说服力。

---

## 六、后续改进方向

1. 引入 BERT-CRF 或 GlobalPointer，进一步提升语义建模能力；
2. 扩展技能实体数据集，增加 SKILL、PROJECT、TOOL 等标签；
3. 接入向量检索和 Reranker，实现简历与岗位 JD 的语义匹配；
4. 构建 Neo4j 知识图谱，实现“候选人—技能—项目—岗位”的可解释关系分析；
5. 最终升级为 GraphRAG 简历岗位智能匹配与问答系统。
"""

    return report


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}\n"
            f"请先运行 python enhanced_matcher.py"
        )

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        result = json.load(f)

    report = generate_report(result)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("增强版岗位匹配分析报告已生成：")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()