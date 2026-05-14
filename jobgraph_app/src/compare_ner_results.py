import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

RULE_RESULT_PATH = OUTPUT_DIR / "rule_ner_eval_result.json"
SKLEARN_RESULT_PATH = OUTPUT_DIR / "sklearn_ner_eval_result.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    rule_result = load_json(RULE_RESULT_PATH)
    sklearn_result = load_json(SKLEARN_RESULT_PATH)

    rule_metrics = rule_result["metrics"]
    sklearn_metrics = sklearn_result["entity_metrics"]

    rows = [
        {
            "method": "Rule-based NER",
            "precision": rule_metrics["precision"],
            "recall": rule_metrics["recall"],
            "f1": rule_metrics["f1"],
            "tp": rule_metrics["tp"],
            "fp": rule_metrics["fp"],
            "fn": rule_metrics["fn"],
        },
        {
            "method": "Sklearn LogisticRegression NER",
            "precision": sklearn_metrics["precision"],
            "recall": sklearn_metrics["recall"],
            "f1": sklearn_metrics["f1"],
            "tp": sklearn_metrics["tp"],
            "fp": sklearn_metrics["fp"],
            "fn": sklearn_metrics["fn"],
        }
    ]

    report = "# NER Baseline 实验对比\n\n"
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

    best_method = max(rows, key=lambda x: x["f1"])

    report += "\n## 实验结论\n\n"
    report += f"当前 F1 最高的方法是：**{best_method['method']}**，F1 = **{best_method['f1']}**。\n\n"
    report += "规则版 NER 依赖人工维护的领域词典，优点是实现简单、可解释性强；缺点是泛化能力有限。\n\n"
    report += "sklearn 版 NER 使用字符上下文特征进行训练，能够学习部分上下文模式，但由于当前数据集规模较小，效果仍然受限。\n\n"
    report += "后续可以使用 BERT-CRF、DeepKE 或 GlobalPointer 进一步提升实体识别效果。\n"

    output_path = OUTPUT_DIR / "ner_experiment_compare.md"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print("NER 实验对比表已生成：")
    print(output_path)
    print("\n===== 实验对比 =====")
    print(report)


if __name__ == "__main__":
    main()