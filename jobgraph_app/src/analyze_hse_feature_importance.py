import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from train_hse_structured_matching_model import build_features


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = BASE_DIR / "data" / "hse_pairs" / "hse_resume_job_pairs_v2.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

IMPORTANCE_CSV_PATH = OUTPUT_DIR / "hse_feature_importance.csv"
IMPORTANCE_MD_PATH = OUTPUT_DIR / "hse_feature_importance_report.md"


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

    print("\n===== 构建结构化特征 =====")
    X = build_features(df)
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\n===== 训练 RandomForest =====")
    model.fit(X_train, y_train)

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    print("\n===== 特征重要性 =====")
    print(importance_df)

    importance_df.to_csv(
        IMPORTANCE_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    report = "# HSE Resume-JD Matching 特征重要性分析\n\n"
    report += "## 一、实验说明\n\n"
    report += (
        "本实验基于 HSE Resume-JD Matching 数据集，"
        "使用 RandomForest-Structured 模型分析各结构化匹配特征的重要性。\n\n"
    )

    report += "## 二、特征重要性排序\n\n"
    report += "| 排名 | 特征 | 重要性 |\n"
    report += "|---:|---|---:|\n"

    for rank, row in enumerate(importance_df.itertuples(), start=1):
        report += f"| {rank} | {row.feature} | {row.importance:.4f} |\n"

    report += "\n## 三、结论\n\n"
    report += (
        "特征重要性可以用于解释模型主要依赖哪些信息进行 Resume-JD 匹配判断。"
        "如果文本长度、地区、薪资等特征权重较高，而技能匹配特征权重较低，"
        "说明当前技能字段解析仍然不足，后续应增强技能抽取和技能归一化能力。\n"
    )

    with open(IMPORTANCE_MD_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("\n===== 文件已保存 =====")
    print("特征重要性 CSV：", IMPORTANCE_CSV_PATH)
    print("特征重要性报告：", IMPORTANCE_MD_PATH)


if __name__ == "__main__":
    main()