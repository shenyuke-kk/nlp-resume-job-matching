import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

LR_RESULT_PATH = OUTPUT_DIR / "sklearn_resume_ner_eval_result.json"
SVC_RESULT_PATH = OUTPUT_DIR / "sklearn_svc_resume_ner_eval_result.json"
CRF_RESULT_PATH = OUTPUT_DIR / "crf_resume_ner_eval_result.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"找不到结果文件：{path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    lr_result = load_json(LR_RESULT_PATH)
    svc_result = load_json(SVC_RESULT_PATH)
    crf_result = load_json(CRF_RESULT_PATH)

    lr_metrics = lr_result["entity_metrics"]
    svc_metrics = svc_result["entity_metrics"]
    crf_metrics = crf_result["entity_metrics"]

    rows = [
        {
            "method": "LogisticRegression",
            "precision": lr_metrics["precision"],
            "recall": lr_metrics["recall"],
            "f1": lr_metrics["f1"],
            "tp": lr_metrics["tp"],
            "fp": lr_metrics["fp"],
            "fn": lr_metrics["fn"],
        },
        {
            "method": "LinearSVC",
            "precision": svc_metrics["precision"],
            "recall": svc_metrics["recall"],
            "f1": svc_metrics["f1"],
            "tp": svc_metrics["tp"],
            "fp": svc_metrics["fp"],
            "fn": svc_metrics["fn"],
        },
        {
            "method": "CRF",
            "precision": crf_metrics["precision"],
            "recall": crf_metrics["recall"],
            "f1": crf_metrics["f1"],
            "tp": crf_metrics["tp"],
            "fp": crf_metrics["fp"],
            "fn": crf_metrics["fn"],
        }
    ]

    best = max(rows, key=lambda x: x["f1"])

    report = "# 真实中文简历 NER 实验对比\n\n"

    report += "## 数据集信息\n\n"
    report += "本实验使用 ModelScope `iic/resume_ner` 中文简历命名实体识别数据集。\n\n"
    report += "- 训练集：3821 条\n"
    report += "- 验证集：463 条\n"
    report += "- 测试集：477 条\n"
    report += "- 实体类型：CONT、EDU、LOC、NAME、ORG、PRO、RACE、TITLE\n\n"

    report += "## Entity-level 实验结果\n\n"
    report += "| 方法 | Precision | Recall | F1 | TP | FP | FN |\n"
    report += "|---|---:|---:|---:|---:|---:|---:|\n"

    for row in rows:
        report += (
            f"| {row['method']} "
            f"| {row['precision']} "
            f"| {row['recall']} "
            f"| {row['f1']} "
            f"| {row['tp']} "
            f"| {row['fp']} "
            f"| {row['fn']} |\n"
        )

    report += "\n## 实验结论\n\n"
    report += f"当前效果最好的方法是：**{best['method']}**，Entity-level F1 = **{best['f1']}**。\n\n"

    report += "实验结果显示：\n\n"
    report += "1. LogisticRegression 作为字符级分类模型，能够学习部分局部特征，但缺乏序列约束，实体边界识别效果较弱。\n"
    report += "2. LinearSVC 在高维稀疏字符特征下优于 LogisticRegression，Entity-level F1 明显提升。\n"
    report += "3. CRF 能够建模 BIO 标签之间的转移关系，显著提升实体边界识别能力，最终 Entity-level F1 达到 0.94。\n\n"

    report += "后续可以继续引入 BERT-CRF、DeepKE 或 GlobalPointer，利用预训练语言模型进一步增强语义表示能力。\n"

    output_path = OUTPUT_DIR / "resume_ner_experiment_compare.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print("真实中文简历 NER 实验对比表已生成：")
    print(output_path)
    print("\n===== 实验报告预览 =====")
    print(report)


if __name__ == "__main__":
    main()