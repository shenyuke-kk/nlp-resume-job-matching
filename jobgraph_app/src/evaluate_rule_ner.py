import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "label_raw" / "ner_samples.jsonl"
OUTPUT_DIR = BASE_DIR / "outputs"


ENTITY_DICT = {
    "SKILL": [
        "Python", "PyTorch", "Transformers", "BERT", "LoRA",
        "RAG", "NLP", "文本分类", "命名实体识别", "NER",
        "语义匹配", "问答系统", "知识图谱", "大模型微调",
        "大模型工作流", "商品信息抽取",
        "token classification", "seqeval", "Trainer"
    ],
    "PROJECT": [
        "nanoGPT", "LoRA 微调实验", "校园二手交易智能体",
        "RAG 问答系统", "知识图谱项目"
    ],
    "TOOL": [
        "FastAPI", "FAISS", "Neo4j"
    ]
}


def read_jsonl(path):
    samples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            samples.append(json.loads(line))

    return samples


def find_entities_by_dict(text):
    """
    使用词典规则抽取实体。
    输出格式：
    (start, end, label, entity_text)
    """
    results = []

    for label, words in ENTITY_DICT.items():
        for word in words:
            start = 0

            while True:
                idx = text.find(word, start)

                if idx == -1:
                    break

                end = idx + len(word)
                results.append((idx, end, label, word))

                start = end

    # 去重
    results = list(set(results))

    return results


def get_gold_entities(sample):
    text = sample["text"]
    entities = sample.get("entities", [])

    results = []

    for entity in entities:
        entity_text = entity["text"]
        label = entity["label"]

        start = 0

        while True:
            idx = text.find(entity_text, start)

            if idx == -1:
                break

            end = idx + len(entity_text)
            results.append((idx, end, label, entity_text))

            start = end

    results = list(set(results))

    return results


def evaluate(samples):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    details = []

    for i, sample in enumerate(samples, start=1):
        text = sample["text"]

        gold_entities = set(get_gold_entities(sample))
        pred_entities = set(find_entities_by_dict(text))

        tp_set = gold_entities & pred_entities
        fp_set = pred_entities - gold_entities
        fn_set = gold_entities - pred_entities

        total_tp += len(tp_set)
        total_fp += len(fp_set)
        total_fn += len(fn_set)

        details.append({
            "sample_id": i,
            "text": text,
            "gold_entities": list(gold_entities),
            "pred_entities": list(pred_entities),
            "tp": list(tp_set),
            "fp": list(fp_set),
            "fn": list(fn_set)
        })

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "sample_count": len(samples)
    }

    return metrics, details


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = read_jsonl(RAW_PATH)

    metrics, details = evaluate(samples)

    print("===== 规则版 NER Baseline 评估结果 =====")
    print(f"样本数：{metrics['sample_count']}")
    print(f"TP：{metrics['tp']}")
    print(f"FP：{metrics['fp']}")
    print(f"FN：{metrics['fn']}")
    print(f"Precision：{metrics['precision']}")
    print(f"Recall：{metrics['recall']}")
    print(f"F1：{metrics['f1']}")

    output_path = OUTPUT_DIR / "rule_ner_eval_result.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metrics": metrics,
                "details": details
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"\n详细评估结果已保存到：{output_path}")


if __name__ == "__main__":
    main()