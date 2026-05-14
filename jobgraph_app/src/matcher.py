from pathlib import Path
from entity_extractor import read_text, extract_skills, extract_projects


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"


def match_resume_job(resume_text: str, job_text: str):
    resume_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_text))

    matched_skills = resume_skills & job_skills
    missing_skills = job_skills - resume_skills
    extra_skills = resume_skills - job_skills

    if len(job_skills) == 0:
        skill_score = 0.0
    else:
        skill_score = len(matched_skills) / len(job_skills) * 100

    if skill_score >= 80:
        level = "高匹配"
    elif skill_score >= 50:
        level = "中等匹配"
    else:
        level = "低匹配"

    return {
        "skill_score": round(skill_score, 2),
        "match_level": level,
        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "extra_skills": sorted(extra_skills),
        "resume_projects": extract_projects(resume_text)
    }


if __name__ == "__main__":
    resume_path = DATA_DIR / "resume_01.txt"
    job_path = DATA_DIR / "job_nlp_01.txt"

    resume_text = read_text(str(resume_path))
    job_text = read_text(str(job_path))

    result = match_resume_job(resume_text, job_text)

    print("===== 简历技能 =====")
    print(result["resume_skills"])

    print("\n===== 岗位要求技能 =====")
    print(result["job_skills"])

    print("\n===== 已匹配技能 =====")
    print(result["matched_skills"])

    print("\n===== 缺失技能 =====")
    print(result["missing_skills"])

    print("\n===== 简历额外技能 =====")
    print(result["extra_skills"])

    print("\n===== 简历项目 =====")
    print(result["resume_projects"])

    print("\n===== 技能匹配分 =====")
    print(result["skill_score"])

    print("\n===== 匹配等级 =====")
    print(result["match_level"])