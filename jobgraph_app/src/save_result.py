import json
from pathlib import Path

from entity_extractor import read_text, extract_entities
from matcher import match_resume_job


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"


def main():
    resume_path = DATA_DIR / "resume_01.txt"
    job_path = DATA_DIR / "job_nlp_01.txt"

    resume_text = read_text(str(resume_path))
    job_text = read_text(str(job_path))

    resume_entities = extract_entities(resume_text)
    job_entities = extract_entities(job_text)
    match_result = match_resume_job(resume_text, job_text)

    output = {
        "resume_file": str(resume_path),
        "job_file": str(job_path),
        "resume_entities": resume_entities,
        "job_entities": job_entities,
        "match_result": match_result
    }

    OUTPUT_DIR.mkdir(exist_ok=True)

    output_path = OUTPUT_DIR / "match_result_01.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"结果已保存到：{output_path}")


if __name__ == "__main__":
    main()