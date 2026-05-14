import csv
import json
from pathlib import Path

from entity_extractor import read_text
from enhanced_matcher import match_resume_job_enhanced


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
JOBS_DIR = BASE_DIR / "data" / "jobs_real"
OUTPUT_DIR = BASE_DIR / "outputs"


def get_job_name(job_text: str, fallback_name: str) -> str:
    """
    从岗位 JD 文本中提取岗位名称。
    如果没有写“岗位名称：”，就使用文件名作为岗位名。
    """
    for line in job_text.splitlines():
        line = line.strip()

        if line.startswith("岗位名称："):
            return line.replace("岗位名称：", "").strip()

        if line.startswith("岗位名称:"):
            return line.replace("岗位名称:", "").strip()

    return fallback_name


def summarize_match_result(job_name: str, job_file: str, result: dict) -> dict:
    """
    提取批量匹配排行榜需要的核心字段。
    """
    return {
        "job_name": job_name,
        "job_file": job_file,
        "final_score": result.get("final_score", 0),
        "skill_score": result.get("skill_score", 0),
        "semantic_score": result.get("semantic_score", 0),
        "structure_score": result.get("structure_score", 0),
        "project_score": result.get("project_score", 0),
        "match_level": result.get("match_level", "未知"),
        "matched_skills": result.get("matched_skills", []),
        "missing_skills": result.get("missing_skills", []),
        "extra_skills": result.get("extra_skills", []),
        "resume_projects": result.get("resume_projects", []),
    }


def batch_match_resume_jobs(resume_file: str = "resume_01.txt"):
    resume_path = RAW_DIR / resume_file

    if not resume_path.exists():
        raise FileNotFoundError(f"找不到简历文件：{resume_path}")

    if not JOBS_DIR.exists():
        raise FileNotFoundError(
            f"找不到岗位目录：{JOBS_DIR}\n"
            f"请先创建 data/jobs，并放入多个岗位 JD txt 文件。"
        )

    job_files = sorted(JOBS_DIR.glob("*.txt"))

    if not job_files:
        raise FileNotFoundError(
            f"{JOBS_DIR} 中没有找到岗位 JD 文件，请放入 .txt 文件。"
        )

    resume_text = read_text(str(resume_path))

    all_results = []

    print("===== 多岗位批量匹配开始 =====")
    print(f"简历文件：{resume_path}")
    print(f"岗位数量：{len(job_files)}")

    for job_path in job_files:
        print(f"\n正在匹配岗位：{job_path.name}")

        job_text = read_text(str(job_path))
        job_name = get_job_name(job_text, job_path.stem)

        result = match_resume_job_enhanced(resume_text, job_text)
        summary = summarize_match_result(job_name, job_path.name, result)

        all_results.append({
            "summary": summary,
            "detail": result,
        })

        print(f"岗位名称：{job_name}")
        print(f"综合分：{summary['final_score']}")
        print(f"匹配等级：{summary['match_level']}")
        print(f"缺失技能：{'、'.join(summary['missing_skills']) if summary['missing_skills'] else '暂无'}")

    all_results.sort(
        key=lambda x: x["summary"]["final_score"],
        reverse=True
    )

    return all_results


def save_json(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "real_jobs_batch_match_results.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\nJSON 结果已保存：{output_path}")


def save_csv(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "real_jobs_batch_match_ranking.csv"

    fieldnames = [
        "rank",
        "job_name",
        "job_file",
        "final_score",
        "skill_score",
        "semantic_score",
        "structure_score",
        "project_score",
        "match_level",
        "matched_skills",
        "missing_skills",
    ]

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rank, item in enumerate(all_results, start=1):
            summary = item["summary"]

            writer.writerow({
                "rank": rank,
                "job_name": summary["job_name"],
                "job_file": summary["job_file"],
                "final_score": summary["final_score"],
                "skill_score": summary["skill_score"],
                "semantic_score": summary["semantic_score"],
                "structure_score": summary["structure_score"],
                "project_score": summary["project_score"],
                "match_level": summary["match_level"],
                "matched_skills": "、".join(summary["matched_skills"]),
                "missing_skills": "、".join(summary["missing_skills"]),
            })

    print(f"CSV 排行榜已保存：{output_path}")


def generate_markdown_report(all_results):
    report = "# 多岗位批量匹配排行榜\n\n"

    report += "## 一、岗位匹配总览\n\n"
    report += "| 排名 | 岗位名称 | 综合分 | 技能分 | 语义分 | 结构分 | 项目分 | 匹配等级 |\n"
    report += "|---:|---|---:|---:|---:|---:|---:|---|\n"

    for rank, item in enumerate(all_results, start=1):
        summary = item["summary"]

        report += (
            f"| {rank} "
            f"| {summary['job_name']} "
            f"| {summary['final_score']} "
            f"| {summary['skill_score']} "
            f"| {summary['semantic_score']} "
            f"| {summary['structure_score']} "
            f"| {summary['project_score']} "
            f"| {summary['match_level']} |\n"
        )

    report += "\n---\n\n"
    report += "## 二、岗位详细分析\n\n"

    for rank, item in enumerate(all_results, start=1):
        summary = item["summary"]

        matched = "、".join(summary["matched_skills"]) if summary["matched_skills"] else "暂无"
        missing = "、".join(summary["missing_skills"]) if summary["missing_skills"] else "暂无"
        projects = "、".join(summary["resume_projects"]) if summary["resume_projects"] else "暂无"

        report += f"### Top {rank}：{summary['job_name']}\n\n"
        report += f"- 综合匹配分：**{summary['final_score']}**\n"
        report += f"- 匹配等级：**{summary['match_level']}**\n"
        report += f"- 技能匹配分：{summary['skill_score']}\n"
        report += f"- 语义相似度分：{summary['semantic_score']}\n"
        report += f"- 结构信息分：{summary['structure_score']}\n"
        report += f"- 项目经历分：{summary['project_score']}\n\n"

        report += f"**已匹配技能：** {matched}\n\n"
        report += f"**缺失技能：** {missing}\n\n"
        report += f"**识别到的项目经历：** {projects}\n\n"

        if summary["missing_skills"]:
            report += "**优化建议：**\n\n"
            report += "建议在简历技能栏或项目经历中补充以下岗位相关能力：\n\n"

            for skill in summary["missing_skills"]:
                report += f"- {skill}\n"

            report += "\n"

        report += "---\n\n"

    best = all_results[0]["summary"]

    report += "## 三、推荐结论\n\n"
    report += (
        f"根据当前简历与多个岗位 JD 的匹配结果，"
        f"最推荐优先投递的岗位是：**{best['job_name']}**，"
        f"综合匹配分为 **{best['final_score']}**，"
        f"匹配等级为 **{best['match_level']}**。\n\n"
    )

    report += "后续可以根据各岗位的缺失技能，对简历进行针对性优化。\n"

    return report


def save_markdown(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "real_jobs_batch_match_report.md"

    report = generate_markdown_report(all_results)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Markdown 报告已保存：{output_path}")


def print_ranking(all_results):
    print("\n===== 多岗位匹配排行榜 =====")

    for rank, item in enumerate(all_results, start=1):
        summary = item["summary"]

        print(
            f"{rank}. {summary['job_name']} | "
            f"综合分：{summary['final_score']} | "
            f"等级：{summary['match_level']} | "
            f"缺失技能：{'、'.join(summary['missing_skills']) if summary['missing_skills'] else '暂无'}"
        )


def main():
    all_results = batch_match_resume_jobs(resume_file="resume_01.txt")

    print_ranking(all_results)

    save_json(all_results)
    save_csv(all_results)
    save_markdown(all_results)

    print("\n===== 批量匹配完成 =====")


if __name__ == "__main__":
    main()