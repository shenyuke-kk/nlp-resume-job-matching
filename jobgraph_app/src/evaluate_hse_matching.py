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
    precision_recall_curve,
    classification_report,
)


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data" / "hse_pairs" / "hse_resume_job_pairs_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

SCORED_PATH = OUTPUT_DIR / "hse_matching_scores.csv"
METRICS_PATH = OUTPUT_DIR / "hse_matching_eval_metrics.json"
REPORT_PATH = OUTPUT_DIR / "hse_matching_eval_report.md"


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = " ".join(text.split())
    return text


def compute_tfidf_similarity(resume_texts, job_texts):
    """
    使用字符级 TF-IDF 计算 Resume 和 JD 的相似度。

    说明：
    HSE 数据集是俄语数据，字符级 n-gram 对俄语、英语、中文都相对稳健，
    不依赖分词器。
    """
    all_texts = resume_texts + job_texts

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_df=0.95,
        max_features=80000,
        lowercase=True,
        norm="l2"
    )

    all_vectors = vectorizer.fit_transform(all_texts)

    n = len(resume_texts)

    resume_vectors = all_vectors[:n]
    job_vectors = all_vectors[n:]

    # 因为 TF-IDF 默认 L2 normalize，所以点积就是 cosine similarity
    similarities = resume_vectors.multiply(job_vectors).sum(axis=1)
    similarities = np.asarray(similarities).reshape(-1)

    return similarities


def find_best_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    best_f1 = -1
    best_threshold = 0.5

    # thresholds 比 precision/recall 少一个
    for i, threshold in enumerate(thresholds):
        p = precision[i]
        r = recall[i]

        if p + r == 0:
            f1 = 0
        else:
            f1 = 2 * p * r / (p + r)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return best_threshold, best_f1


def evaluate(y_true, scores):
    if len(set(y_true)) < 2:
        raise ValueError("标签中只有一个类别，无法计算 AUC。")

    best_threshold, best_threshold_f1 = find_best_threshold(y_true, scores)

    y_pred = (scores >= best_threshold).astype(int)

    metrics = {
        "sample_count": int(len(y_true)),
        "positive_count": int(np.sum(y_true == 1)),
        "negative_count": int(np.sum(y_true == 0)),
        "best_threshold": round(float(best_threshold), 6),

        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),

        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "average_precision": round(float(average_precision_score(y_true, scores)), 4),

        "mean_score_positive": round(float(np.mean(scores[y_true == 1])), 4),
        "mean_score_negative": round(float(np.mean(scores[y_true == 0])), 4),
    }

    return metrics, y_pred


def generate_report(metrics):
    report = f"""# HSE Resume-JD Matching 真实匹配评估报告

## 一、实验数据

本实验使用 HSE Hackathon Resume-Job Matching 数据集构造 Resume-JD 成对匹配样本。

- 样本数：{metrics["sample_count"]}
- 正样本 Invitation / Приглашение：{metrics["positive_count"]}
- 负样本 Rejection / Отказ：{metrics["negative_count"]}

标签定义：

| 标签 | 含义 | 数值 |
|---|---|---:|
| Приглашение | 邀请 | 1 |
| Отказ | 拒绝 | 0 |

---

## 二、匹配方法

当前实验使用字符级 TF-IDF + Cosine Similarity 作为轻量匹配 baseline。

由于 HSE 数据集为俄语数据，字符级 n-gram 方法不依赖分词器，能够作为跨语言文本匹配的基础 baseline。

---

## 三、评估结果

| 指标 | 数值 |
|---|---:|
| Accuracy | {metrics["accuracy"]} |
| Precision | {metrics["precision"]} |
| Recall | {metrics["recall"]} |
| F1 | {metrics["f1"]} |
| ROC-AUC | {metrics["roc_auc"]} |
| Average Precision | {metrics["average_precision"]} |
| Best Threshold | {metrics["best_threshold"]} |
| 正样本平均匹配分 | {metrics["mean_score_positive"]} |
| 负样本平均匹配分 | {metrics["mean_score_negative"]} |

---

## 四、实验结论

该实验用于验证匹配分是否能够区分 Invitation 和 Rejection 样本。

如果 ROC-AUC 高于 0.5，说明当前匹配分对真实招聘响应有一定区分能力；如果接近 0.5，则说明单纯 TF-IDF 相似度不足以表达真实招聘匹配关系，后续需要引入技能抽取、岗位经验要求、学历要求、语义向量模型或学习型匹配模型。

---

## 五、后续改进方向

1. 引入英文 / 多语言技能词典，计算技能重合分；
2. 使用 Sentence-BERT / BGE / multilingual embedding 计算深度语义相似度；
3. 加入学历、经验、薪资、地区等结构化特征；
4. 使用 LogisticRegression / XGBoost 训练监督式匹配模型；
5. 使用 nDCG@K、MRR、Recall@K 评估排序效果。
"""

    return report


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}\n"
            f"请先运行 python prepare_hse_pairs.py"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("===== 读取 HSE Resume-JD 匹配样本 =====")
    df = pd.read_csv(INPUT_PATH)

    print("数据形状：", df.shape)
    print("列名：", df.columns.tolist())

    df["resume_text"] = df["resume_text"].apply(clean_text)
    df["job_text"] = df["job_text"].apply(clean_text)

    df = df[
        (df["resume_text"].str.len() > 50)
        & (df["job_text"].str.len() > 50)
        & (df["label"].isin([0, 1]))
    ].copy()

    print("清洗后样本数：", len(df))
    print("\n标签分布：")
    print(df["label_name"].value_counts())

    resume_texts = df["resume_text"].tolist()
    job_texts = df["job_text"].tolist()
    y_true = df["label"].astype(int).values

    print("\n===== 计算 TF-IDF 匹配分 =====")
    scores = compute_tfidf_similarity(resume_texts, job_texts)

    df["match_score"] = scores
    df["match_score_100"] = (scores * 100).round(2)

    print("匹配分计算完成")
    print("分数范围：", round(float(scores.min()), 4), "~", round(float(scores.max()), 4))

    print("\n===== 计算评估指标 =====")
    metrics, y_pred = evaluate(y_true, scores)

    df["pred_label"] = y_pred

    print("\n===== 评估结果 =====")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\n===== 分类报告 =====")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Rejection", "Invitation"],
        zero_division=0
    ))

    df.to_csv(SCORED_PATH, index=False, encoding="utf-8-sig")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report = generate_report(metrics)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n===== 文件已保存 =====")
    print("打分结果：", SCORED_PATH)
    print("评估指标：", METRICS_PATH)
    print("评估报告：", REPORT_PATH)


if __name__ == "__main__":
    main()