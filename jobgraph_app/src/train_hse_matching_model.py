import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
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

INPUT_PATH = BASE_DIR / "data" / "hse_pairs" / "hse_resume_job_pairs_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

METRICS_PATH = OUTPUT_DIR / "hse_supervised_matching_metrics.json"
REPORT_PATH = OUTPUT_DIR / "hse_supervised_matching_report.md"


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def tokenize_simple(text):
    text = clean_text(text).lower()
    tokens = text.replace("[", " ").replace("]", " ").replace("{", " ").replace("}", " ")
    tokens = tokens.replace('"', " ").replace("'", " ").replace(",", " ").replace(":", " ")
    return set(t for t in tokens.split() if len(t) >= 2)


def jaccard_similarity(a, b):
    set_a = tokenize_simple(a)
    set_b = tokenize_simple(b)

    if not set_a or not set_b:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def compute_tfidf_pair_similarity(text_a, text_b, analyzer="char_wb", ngram_range=(3, 5)):
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=1,
        max_features=30000,
        lowercase=True,
        norm="l2"
    )

    vectors = vectorizer.fit_transform([text_a, text_b])
    score = vectors[0].multiply(vectors[1]).sum()

    return float(score)


def build_features(df):
    features = []

    for _, row in df.iterrows():
        resume = clean_text(row["resume_text"])
        job = clean_text(row["job_text"])

        resume_len = len(resume)
        job_len = len(job)

        char_sim = compute_tfidf_pair_similarity(
            resume,
            job,
            analyzer="char_wb",
            ngram_range=(3, 5)
        )

        word_sim = compute_tfidf_pair_similarity(
            resume,
            job,
            analyzer="word",
            ngram_range=(1, 2)
        )

        jaccard = jaccard_similarity(resume, job)

        len_ratio = min(resume_len, job_len) / max(resume_len, job_len) if max(resume_len, job_len) > 0 else 0

        features.append({
            "char_tfidf_sim": char_sim,
            "word_tfidf_sim": word_sim,
            "token_jaccard": jaccard,
            "resume_len": resume_len,
            "job_len": job_len,
            "len_ratio": len_ratio,
        })

    feature_df = pd.DataFrame(features)

    return feature_df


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


def generate_report(all_metrics):
    report = "# HSE Resume-JD Supervised Matching 实验报告\n\n"

    report += "## 一、实验说明\n\n"
    report += (
        "本实验基于 HSE Hackathon Resume-Job Matching 数据集，"
        "使用 resume_text 与 job_text 构造匹配特征，并训练监督式分类模型预测 Invitation / Rejection。\n\n"
    )

    report += "## 二、模型对比结果\n\n"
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

    report += "\n## 三、实验结论\n\n"
    report += f"当前 ROC-AUC 最高的模型是：**{best['model']}**，ROC-AUC = **{best['roc_auc']}**。\n\n"
    report += (
        "相比单纯 TF-IDF 相似度，监督式模型能够综合多个文本匹配特征，"
        "更适合用于真实 Resume-JD 匹配标签预测。后续可以进一步引入技能抽取、学历要求、工作经验、地区、薪资等结构化特征。"
    )

    return report


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}\n"
            f"请先运行 python prepare_hse_pairs.py"
        )

    print("===== 读取 HSE 匹配样本 =====")
    df = pd.read_csv(INPUT_PATH)

    df["resume_text"] = df["resume_text"].apply(clean_text)
    df["job_text"] = df["job_text"].apply(clean_text)

    df = df[
        (df["resume_text"].str.len() > 50)
        & (df["job_text"].str.len() > 50)
        & (df["label"].isin([0, 1]))
    ].copy()

    print("样本数：", len(df))
    print("标签分布：")
    print(df["label_name"].value_counts())

    print("\n===== 构建匹配特征 =====")
    X = build_features(df)
    y = df["label"].astype(int).values

    print("特征列：", X.columns.tolist())
    print("特征形状：", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = [
        (
            "LogisticRegression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000
                ))
            ])
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=200,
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

    report = generate_report(all_metrics)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n===== 文件已保存 =====")
    print("评估指标：", METRICS_PATH)
    print("实验报告：", REPORT_PATH)


if __name__ == "__main__":
    main()