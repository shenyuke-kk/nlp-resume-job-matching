import re
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = Path(r"E:\project\nlp_job_graphrag\datasets\real_jobs\job_title_des.csv")

OUTPUT_DIR = BASE_DIR / "data" / "jobs_real"


TARGET_KEYWORDS = [
    "nlp", "natural language processing",
    "machine learning", "deep learning",
    "artificial intelligence", "ai",
    "data scientist", "data analyst", "data science",
    "algorithm", "llm", "large language model",
    "python", "pytorch", "transformer",
    "software engineer", "backend", "research"
]


def find_column(columns, candidates):
    lower_map = {col.lower().strip(): col for col in columns}

    for candidate in candidates:
        candidate = candidate.lower().strip()
        if candidate in lower_map:
            return lower_map[candidate]

    for col in columns:
        col_lower = col.lower()
        for candidate in candidates:
            if candidate.lower() in col_lower:
                return col

    return None


def clean_text(text):
    text = str(text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_filename(text, max_len=40):
    text = re.sub(r"[\\/:*?\"<>|]", "_", text)
    text = re.sub(r"\s+", "_", text)
    return text[:max_len]


def is_target_job(title, desc):
    full_text = f"{title} {desc}".lower()
    return any(keyword in full_text for keyword in TARGET_KEYWORDS)


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"找不到 CSV 文件：{CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print("===== 原始数据 =====")
    print("数据形状：", df.shape)
    print("列名：", df.columns.tolist())

    title_col = find_column(
        df.columns,
        ["Job Title", "job_title", "title", "Title"]
    )

    desc_col = find_column(
        df.columns,
        ["Job Description", "job_description", "description", "Description"]
    )

    if title_col is None:
        raise ValueError("没有找到岗位标题列，请检查 CSV 列名。")

    if desc_col is None:
        raise ValueError("没有找到岗位描述列，请检查 CSV 列名。")

    print("\n识别到岗位标题列：", title_col)
    print("识别到岗位描述列：", desc_col)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 清空旧的真实岗位文件，避免混乱
    for old_file in OUTPUT_DIR.glob("*.txt"):
        old_file.unlink()

    selected = []

    for _, row in df.iterrows():
        title = clean_text(row.get(title_col, ""))
        desc = clean_text(row.get(desc_col, ""))

        if not title or not desc:
            continue

        if is_target_job(title, desc):
            selected.append((title, desc))

    print("\n筛选到目标岗位数量：", len(selected))

    # 最多取 50 个，避免第一次跑太慢
    selected = selected[:50]

    for idx, (title, desc) in enumerate(selected, start=1):
        filename = f"real_job_{idx:03d}_{safe_filename(title)}.txt"
        output_path = OUTPUT_DIR / filename

        content = f"""岗位名称：{title}

岗位要求：
{desc}
"""

        output_path.write_text(content, encoding="utf-8")

    print(f"已生成真实岗位 JD 文件数量：{len(selected)}")
    print(f"输出目录：{OUTPUT_DIR}")

    if selected:
        print("\n===== 示例岗位 =====")
        print("岗位名称：", selected[0][0])
        print("岗位描述预览：", selected[0][1][:300])


if __name__ == "__main__":
    main()