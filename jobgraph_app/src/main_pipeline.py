import json
from pathlib import Path

from entity_extractor import read_text
from enhanced_matcher import match_resume_job_enhanced
from enhanced_report_generator import generate_report


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"


def run_pipeline(resume_file: str, job_file: str):
    resume_path = DATA_DIR / resume_file
    job_path = DATA_DIR / job_file

    if not resume_path.exists():
        raise FileNotFoundError(f"找不到简历文件：{resume_path}")

    if not job_path.exists():
        raise FileNotFoundError(f"找不到岗位文件：{job_path}")

    print("===== 读取输入文件 =====")
    print(f"简历文件：{resume_path}")
    print(f"岗位文件：{job_path}")

    resume_text = read_text(str(resume_path))
    job_text = read_text(str(job_path))

    print("\n===== 开始执行增强版岗位匹配 =====")
    result = match_resume_job_enhanced(resume_text, job_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / "pipeline_match_result.json"
    report_path = OUTPUT_DIR / "pipeline_match_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"JSON 结果已保存：{json_path}")

    report = generate_report(result)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Markdown 报告已生成：{report_path}")

    print("\n===== 匹配结果摘要 =====")
    print(f"综合匹配分：{result['final_score']}")
    print(f"技能匹配分：{result['skill_score']}")
    print(f"结构信息分：{result['structure_score']}")
    print(f"匹配等级：{result['match_level']}")
    print(f"已匹配技能：{'、'.join(result['matched_skills']) if result['matched_skills'] else '暂无'}")
    print(f"缺失技能：{'、'.join(result['missing_skills']) if result['missing_skills'] else '暂无'}")

    return result


def main():
    run_pipeline(
        resume_file="resume_01.txt",
        job_file="job_nlp_01.txt"
    )


if __name__ == "__main__":
    main()