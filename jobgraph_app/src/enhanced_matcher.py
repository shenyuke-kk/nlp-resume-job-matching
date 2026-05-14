import json
from pathlib import Path
from skill_normalizer import normalize_skills

from entity_extractor import read_text, extract_skills, extract_projects
from resume_crf_extractor import extract_resume_entities_by_crf
from semantic_matcher import compute_semantic_score


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"


def compute_skill_score(resume_skills, job_skills):
    if len(job_skills) == 0:
        return 0.0

    matched_skills = resume_skills & job_skills
    return len(matched_skills) / len(job_skills) * 100


def compute_structure_score(crf_entities):
    """
    根据 CRF 抽取到的学历、学校、专业、职称等结构化信息打分。
    """
    education_items = crf_entities.get("EDU", [])
    org_items = crf_entities.get("ORG", [])
    pro_items = crf_entities.get("PRO", [])
    title_items = crf_entities.get("TITLE", [])

    structure_score = 0

    if education_items:
        structure_score += 30

    if org_items:
        structure_score += 30

    if pro_items:
        structure_score += 25

    if title_items:
        structure_score += 15

    return min(structure_score, 100)


def compute_project_score(resume_projects):
    """
    简单项目分：
    有项目经历说明候选人具备一定实践基础。
    """
    if not resume_projects:
        return 0.0

    score = 60 + (len(resume_projects) - 1) * 15

    return min(score, 100)


def match_resume_job_enhanced(resume_text: str, job_text: str):
    # 1. CRF 抽取简历结构化信息
    crf_entities = extract_resume_entities_by_crf(resume_text)

    # 2. 规则词典抽取技能和项目
    raw_resume_skills = set(extract_skills(resume_text))
    raw_job_skills = set(extract_skills(job_text))

    resume_skills = normalize_skills(raw_resume_skills)
    job_skills = normalize_skills(raw_job_skills)

    resume_projects = extract_projects(resume_text)

    # 3. 技能匹配
    matched_skills = resume_skills & job_skills
    missing_skills = job_skills - resume_skills
    extra_skills = resume_skills - job_skills

    skill_score = compute_skill_score(resume_skills, job_skills)

    # 4. 结构信息分
    structure_score = compute_structure_score(crf_entities)

    # 5. 项目经历分
    project_score = compute_project_score(resume_projects)

    # 6. 语义相似度分
    semantic_score = compute_semantic_score(resume_text, job_text)

    # 7. 提取结构化字段
    education_items = crf_entities.get("EDU", [])
    org_items = crf_entities.get("ORG", [])
    pro_items = crf_entities.get("PRO", [])
    title_items = crf_entities.get("TITLE", [])

    education_texts = [item["text"] for item in education_items]
    org_texts = [item["text"] for item in org_items]
    pro_texts = [item["text"] for item in pro_items]
    title_texts = [item["text"] for item in title_items]

    # 8. 综合评分
    final_score = (
        skill_score * 0.45
        + semantic_score * 0.30
        + structure_score * 0.15
        + project_score * 0.10
    )

    if final_score >= 80:
        match_level = "高匹配"
    elif final_score >= 50:
        match_level = "中等匹配"
    else:
        match_level = "低匹配"

    return {
        "final_score": round(final_score, 2),
        "skill_score": round(skill_score, 2),
        "semantic_score": round(semantic_score, 2),
        "structure_score": round(structure_score, 2),
        "project_score": round(project_score, 2),
        "match_level": match_level,

        "crf_entities": crf_entities,

        "raw_resume_skills": sorted(raw_resume_skills),
        "raw_job_skills": sorted(raw_job_skills),

        "resume_skills": sorted(resume_skills),
        "job_skills": sorted(job_skills),
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "extra_skills": sorted(extra_skills),

        "resume_projects": resume_projects,

        "education": education_texts,
        "organizations": org_texts,
        "majors": pro_texts,
        "titles": title_texts
    }


def main():
    resume_text = read_text(str(DATA_DIR / "resume_01.txt"))
    job_text = read_text(str(DATA_DIR / "job_nlp_01.txt"))

    result = match_resume_job_enhanced(resume_text, job_text)

    print("===== 增强版简历岗位匹配结果 =====")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "enhanced_match_result_01.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到：{output_path}")


if __name__ == "__main__":
    main()