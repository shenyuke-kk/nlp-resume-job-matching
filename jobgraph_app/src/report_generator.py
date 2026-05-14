from pathlib import Path

from entity_extractor import read_text
from matcher import match_resume_job


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"


def generate_report(result):
    matched = "、".join(result["matched_skills"]) if result["matched_skills"] else "暂无"
    missing = "、".join(result["missing_skills"]) if result["missing_skills"] else "暂无"
    extra = "、".join(result["extra_skills"]) if result["extra_skills"] else "暂无"
    projects = "、".join(result["resume_projects"]) if result["resume_projects"] else "暂无"

    report = f"""# 简历与岗位匹配分析报告

## 一、总体匹配结论

当前简历与目标岗位的技能匹配分为：**{result["skill_score"]} 分**。

匹配等级：**{result["match_level"]}**。

## 二、已匹配技能

{matched}

这些技能说明候选人与岗位要求存在一定重合，能够支撑基础的 NLP 算法岗申请。

## 三、缺失技能

{missing}

这些是岗位要求中出现，但简历中暂未明确体现的技能。建议后续在项目经历或技能栏中补充相关内容。

## 四、简历额外技能

{extra}

这些技能虽然不一定直接出现在岗位 JD 中，但可以作为简历亮点保留。

## 五、相关项目经历

{projects}

建议在简历中突出这些项目与 NLP、RAG、信息抽取、模型微调之间的关系。

## 六、简历优化建议

1. 在项目经历中明确写出使用的 NLP 技术，例如文本分类、命名实体识别、RAG、知识图谱等。
2. 如果岗位要求语义匹配、问答系统或知识图谱，建议补充一个 GraphRAG 项目。
3. 在项目描述中加入可量化指标，例如 Precision、Recall、F1、Recall@K、MRR 等。
4. 将“学习过某技术”改成“实现了某模块，并完成实验评估”，这样更像研发经历。
"""
    return report


def main():
    resume_text = read_text(str(DATA_DIR / "resume_01.txt"))
    job_text = read_text(str(DATA_DIR / "job_nlp_01.txt"))

    result = match_resume_job(resume_text, job_text)
    report = generate_report(result)

    OUTPUT_DIR.mkdir(exist_ok=True)

    report_path = OUTPUT_DIR / "match_report_01.md"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"报告已生成：{report_path}")


if __name__ == "__main__":
    main()