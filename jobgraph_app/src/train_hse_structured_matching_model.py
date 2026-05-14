import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data" / "hse_pairs" / "hse_resume_job_pairs_v2.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

METRICS_PATH = OUTPUT_DIR / "hse_structured_matching_metrics.json"
REPORT_PATH = OUTPUT_DIR / "hse_structured_matching_report.md"


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value)
    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def to_float(value):
    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def token_set(text):
    text = clean_text(text).lower()
    tokens = re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9+#.]+", text)
    return set(t for t in tokens if len(t) >= 2)


def jaccard_text(a, b):
    set_a = token_set(a)
    set_b = token_set(b)

    if not set_a or not set_b:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def salary_overlap(row):
    cv_min = to_float(row.get("salaryMin_cv"))
    cv_max = to_float(row.get("salaryMax_cv"))
    job_min = to_float(row.get("salaryMin_vacancy"))
    job_max = to_float(row.get("salaryMax_vacancy"))

    if cv_max == 0:
        cv_max = cv_min
    if job_max == 0:
        job_max = job_min

    if cv_min == 0 or job_min == 0:
        return 0.0

    left = max(cv_min, job_min)
    right = min(cv_max, job_max)

    if right >= left:
        return 1.0

    return 0.0


def build_features(df):
    rows = []

    for _, row in df.iterrows():
        resume_text = clean_text(row.get("resume_text"))
        job_text = clean_text(row.get("job_text"))

        title_sim = jaccard_text(
            row.get("positionName"),
            row.get("vacancyName")
        )

        hard_skill_sim = jaccard_text(
            row.get("hardSkills_cv"),
            row.get("hardSkills_vacancy")
        )

        skill_sim = jaccard_text(
            row.get("skills_cv"),
            row.get("skills_vacancy")
        )

        soft_skill_sim = jaccard_text(
            row.get("softSkills_cv"),
            row.get("softSkills_vacancy")
        )

        education_sim = jaccard_text(
            row.get("education"),
            row.get("educationRequirements")
        )

        full_text_sim = jaccard_text(
            resume_text,
            job_text
        )

        location_sim = jaccard_text(
            row.get("localityName"),
            row.get("regionName")
        )

        resume_len = len(resume_text)
        job_len = len(job_text)

        len_ratio = (
            min(resume_len, job_len) / max(resume_len, job_len)
            if max(resume_len, job_len) > 0
            else 0.0
        )

        cv_exp = to_float(row.get("experience"))

        rows.append({
            "title_sim": title_sim,
            "hard_skill_sim": hard_skill_sim,
            "skill_sim": skill_sim,
            "soft_skill_sim": soft_skill_sim,
            "education_sim": education_sim,
            "full_text_sim": full_text_sim,
            "location_sim": location_sim,
            "salary_overlap": salary_overlap(row),
            "cv_experience": cv_exp,
            "resume_len": resume_len,
            "job_len": job_len,
            "len_ratio": len_ratio,
        })

    return pd.DataFrame(rows)


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = y_pred

    metrics = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "average_precision": round(float(average_precision_score(y_test, y_score)), 4),
    }

    print(f"\n===== {name} 评估结果 =====")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    print("\n分类报告：")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Rejection", "Invitation"],
        zero_division=0
    ))

    return metrics


def generate_report(all_metrics, feature_names):
    report = "# HSE Resume-JD Structured Matching 实验报告\n\n"

    report += "## 一、实验说明\n\n"
    report += (
        "本实验基于 HSE Hackathon Resume-Job Matching 数据集，"
        "在文本相似度之外加入岗位名称、技能、学历、薪资、地区、经验等结构化匹配特征，"
        "训练监督式模型预测 Invitation / Rejection。\n\n"
    )

    report += "## 二、使用特征\n\n"
    for feature in feature_names:
        report += f"- {feature}\n"

    report += "\n## 三、模型对比结果\n\n"
    report += "| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |\n"
    report += "|---|---:|---:|---:|---:|---:|---:|\n"

    for m in all_metrics:
        report += (
            f"| {m['model']} "
            f"| {m['accuracy']} "
            f"| {m['precision']} "
            f"| {m['recall']} "
            f"| {m['f1']} "
            f"| {m['roc_auc']} "
            f"| {m['average_precision']} |\n"
        )

    best = max(all_metrics, key=lambda x: x["roc_auc"])

    report += "\n## 四、实验结论\n\n"
    report += f"当前 ROC-AUC 最高的模型是：**{best['model']}**，ROC-AUC = **{best['roc_auc']}**。\n\n"
    report += (
        "相比单纯 TF-IDF 文本相似度，结构化特征能够更贴近真实招聘匹配逻辑。"
        "后续可以继续加入更细粒度的技能抽取、多语言向量模型和学习排序方法。"
    )

    return report


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}\n"
            f"请先运行 python prepare_hse_pairs_v2.py"
        )

    print("===== 读取 HSE v2 匹配样本 =====")
    df = pd.read_csv(INPUT_PATH)

    df = df[df["label"].isin([0, 1])].copy()

    print("样本数：", len(df))
    print("标签分布：")
    print(df["label_name"].value_counts())

    print("\n===== 构建结构化匹配特征 =====")
    X = build_features(df)
    y = df["label"].astype(int).values

    print("特征列：", X.columns.tolist())
    print("特征形状：", X.shape)
    print("\n特征均值：")
    print(X.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = [
        (
            "LogisticRegression-Structured",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000
                ))
            ])
        ),
        (
            "RandomForest-Structured",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]

    all_metrics = []

    for name, model in models:
        metrics = evaluate_model(
            name,
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )
        all_metrics.append(metrics)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)

    report = generate_report(all_metrics, X.columns.tolist())

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n===== 文件已保存 =====")
    print("评估指标：", METRICS_PATH)
    print("实验报告：", REPORT_PATH)


if __name__ == "__main__":
    main()