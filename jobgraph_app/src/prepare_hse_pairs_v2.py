from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

CSV_PATH = Path(r"E:\project\nlp_job_graphrag\datasets\hse_hackathon\train.csv")
OUTPUT_PATH = BASE_DIR / "data" / "hse_pairs" / "hse_resume_job_pairs_v2.csv"


USE_COLS = [
    "idCv",
    "idVacancy",
    "cv_status",

    # resume side
    "positionName",
    "academicDegree",
    "skills_cv",
    "hardSkills_cv",
    "softSkills_cv",
    "educationList",
    "workExperienceList",
    "experience",
    "education",
    "salaryMin_cv",
    "salaryMax_cv",
    "localityName",

    # vacancy side
    "vacancyName",
    "professionalSphereName",
    "educationRequirements",
    "hardSkills_vacancy",
    "softSkills_vacancy",
    "skills_vacancy",
    "experienceRequirements",
    "qualifications",
    "responsibilities",
    "positionRequirements",
    "additionalRequirements",
    "salaryMin_vacancy",
    "salaryMax_vacancy",
    "regionName",
]

LABEL_MAP = {
    "Приглашение": 1,
    "Отказ": 0,
}


def clean_text(value):
    if pd.isna(value):
        return ""

    text = str(value)
    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def build_resume_text(row):
    parts = [
        f"Desired position: {clean_text(row.get('positionName'))}",
        f"Academic degree: {clean_text(row.get('academicDegree'))}",
        f"Experience: {clean_text(row.get('experience'))}",
        f"CV skills: {clean_text(row.get('skills_cv'))}",
        f"Hard skills: {clean_text(row.get('hardSkills_cv'))}",
        f"Soft skills: {clean_text(row.get('softSkills_cv'))}",
        f"Education: {clean_text(row.get('educationList'))}",
        f"Work experience: {clean_text(row.get('workExperienceList'))}",
    ]

    return "\n".join([p for p in parts if p.strip() and not p.endswith(":")])


def build_job_text(row):
    parts = [
        f"Job title: {clean_text(row.get('vacancyName'))}",
        f"Professional sphere: {clean_text(row.get('professionalSphereName'))}",
        f"Education requirements: {clean_text(row.get('educationRequirements'))}",
        f"Experience requirements: {clean_text(row.get('experienceRequirements'))}",
        f"Vacancy skills: {clean_text(row.get('skills_vacancy'))}",
        f"Hard skills: {clean_text(row.get('hardSkills_vacancy'))}",
        f"Soft skills: {clean_text(row.get('softSkills_vacancy'))}",
        f"Qualifications: {clean_text(row.get('qualifications'))}",
        f"Responsibilities: {clean_text(row.get('responsibilities'))}",
        f"Position requirements: {clean_text(row.get('positionRequirements'))}",
        f"Additional requirements: {clean_text(row.get('additionalRequirements'))}",
    ]

    return "\n".join([p for p in parts if p.strip() and not p.endswith(":")])


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []
    max_samples = 5000
    chunk_size = 20000

    print("===== 开始读取 HSE 数据集 =====")
    print("输入文件：", CSV_PATH)

    reader = pd.read_csv(
        CSV_PATH,
        sep="|",
        engine="python",
        usecols=lambda col: col in USE_COLS,
        chunksize=chunk_size,
    )

    for chunk_id, chunk in enumerate(reader, start=1):
        print(f"正在处理 chunk {chunk_id}，大小：{len(chunk)}")

        for _, row in chunk.iterrows():
            status = clean_text(row.get("cv_status"))

            if status not in LABEL_MAP:
                continue

            resume_text = build_resume_text(row)
            job_text = build_job_text(row)

            if len(resume_text) < 50 or len(job_text) < 50:
                continue

            results.append({
                "idCv": clean_text(row.get("idCv")),
                "idVacancy": clean_text(row.get("idVacancy")),
                "label_name": status,
                "label": LABEL_MAP[status],
                "resume_text": resume_text,
                "job_text": job_text,

                "positionName": clean_text(row.get("positionName")),
                "vacancyName": clean_text(row.get("vacancyName")),
                "experience": clean_text(row.get("experience")),
                "experienceRequirements": clean_text(row.get("experienceRequirements")),

                "skills_cv": clean_text(row.get("skills_cv")),
                "skills_vacancy": clean_text(row.get("skills_vacancy")),
                "hardSkills_cv": clean_text(row.get("hardSkills_cv")),
                "hardSkills_vacancy": clean_text(row.get("hardSkills_vacancy")),
                "softSkills_cv": clean_text(row.get("softSkills_cv")),
                "softSkills_vacancy": clean_text(row.get("softSkills_vacancy")),

                "education": clean_text(row.get("education")),
                "educationRequirements": clean_text(row.get("educationRequirements")),
                "salaryMin_cv": clean_text(row.get("salaryMin_cv")),
                "salaryMax_cv": clean_text(row.get("salaryMax_cv")),
                "salaryMin_vacancy": clean_text(row.get("salaryMin_vacancy")),
                "salaryMax_vacancy": clean_text(row.get("salaryMax_vacancy")),
                "localityName": clean_text(row.get("localityName")),
                "regionName": clean_text(row.get("regionName")),
            })

            if len(results) >= max_samples:
                break

        if len(results) >= max_samples:
            break

    output_df = pd.DataFrame(results)

    print("\n===== 转换完成 =====")
    print("样本数：", len(output_df))

    if len(output_df) > 0:
        print("\n标签分布：")
        print(output_df["label_name"].value_counts())

    output_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n输出文件：", OUTPUT_PATH)


if __name__ == "__main__":
    main()