import pickle
import json
from pathlib import Path

import sklearn_crfsuite
from sklearn_crfsuite import metrics


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed_resume_ner"
OUTPUT_DIR = BASE_DIR / "outputs"


def read_bio_file(path):
    samples = []
    chars = []
    labels = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if not line:
                if chars:
                    samples.append({
                        "chars": chars,
                        "labels": labels
                    })
                    chars = []
                    labels = []
                continue

            parts = line.split()

            if len(parts) != 2:
                continue

            char, label = parts
            chars.append(char)
            labels.append(label)

    if chars:
        samples.append({
            "chars": chars,
            "labels": labels
        })

    return samples


def is_chinese_char(ch):
    return "\u4e00" <= ch <= "\u9fff"


def char_features(chars, i):
    ch = chars[i]

    features = {
        "bias": 1.0,
        "char": ch,
        "is_digit": ch.isdigit(),
        "is_alpha": ch.isalpha(),
        "is_ascii": ch.isascii(),
        "is_chinese": is_chinese_char(ch),
    }

    if i > 0:
        prev_ch = chars[i - 1]
        features.update({
            "-1:char": prev_ch,
            "-1:is_chinese": is_chinese_char(prev_ch),
            "-1:bigram": prev_ch + ch,
        })
    else:
        features["BOS"] = True

    if i > 1:
        prev2_ch = chars[i - 2]
        features.update({
            "-2:char": prev2_ch,
            "-2:trigram": prev2_ch + chars[i - 1] + ch,
        })

    if i < len(chars) - 1:
        next_ch = chars[i + 1]
        features.update({
            "+1:char": next_ch,
            "+1:is_chinese": is_chinese_char(next_ch),
            "+1:bigram": ch + next_ch,
        })
    else:
        features["EOS"] = True

    if i < len(chars) - 2:
        next2_ch = chars[i + 2]
        features.update({
            "+2:char": next2_ch,
            "+2:trigram": ch + chars[i + 1] + next2_ch,
        })

    return features


def sentence_to_features(sample):
    chars = sample["chars"]
    return [char_features(chars, i) for i in range(len(chars))]


def sentence_to_labels(sample):
    return sample["labels"]


def bio_to_entities(chars, labels):
    entities = []
    start = None
    entity_type = None

    for i, label in enumerate(labels):
        if label == "O":
            if start is not None:
                entity_text = "".join(chars[start:i])
                entities.append((start, i, entity_type, entity_text))
                start = None
                entity_type = None
            continue

        if "-" not in label:
            continue

        prefix, current_type = label.split("-", 1)

        if prefix == "B":
            if start is not None:
                entity_text = "".join(chars[start:i])
                entities.append((start, i, entity_type, entity_text))

            start = i
            entity_type = current_type

        elif prefix == "I":
            if start is None:
                start = i
                entity_type = current_type
            elif current_type != entity_type:
                entity_text = "".join(chars[start:i])
                entities.append((start, i, entity_type, entity_text))
                start = i
                entity_type = current_type

    if start is not None:
        entity_text = "".join(chars[start:])
        entities.append((start, len(chars), entity_type, entity_text))

    return set(entities)


def evaluate_entity_level(test_samples, pred_labels_list):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    details = []

    for idx, sample in enumerate(test_samples, start=1):
        chars = sample["chars"]
        gold_labels = sample["labels"]
        pred_labels = pred_labels_list[idx - 1]

        gold_entities = bio_to_entities(chars, gold_labels)
        pred_entities = bio_to_entities(chars, pred_labels)

        tp = gold_entities & pred_entities
        fp = pred_entities - gold_entities
        fn = gold_entities - pred_entities

        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        details.append({
            "sample_id": idx,
            "text": "".join(chars),
            "gold_entities": list(gold_entities),
            "pred_entities": list(pred_entities),
            "tp": list(tp),
            "fp": list(fp),
            "fn": list(fn),
        })

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "sample_count": len(test_samples)
    }, details


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_samples = read_bio_file(DATA_DIR / "train.bio")
    dev_samples = read_bio_file(DATA_DIR / "dev.bio")
    test_samples = read_bio_file(DATA_DIR / "test.bio")

    print("===== 数据集信息 =====")
    print(f"训练集样本数：{len(train_samples)}")
    print(f"验证集样本数：{len(dev_samples)}")
    print(f"测试集样本数：{len(test_samples)}")

    X_train = [sentence_to_features(s) for s in train_samples]
    y_train = [sentence_to_labels(s) for s in train_samples]

    X_test = [sentence_to_features(s) for s in test_samples]
    y_test = [sentence_to_labels(s) for s in test_samples]

    print("\n===== 开始训练 CRF NER baseline =====")

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True
    )

    crf.fit(X_train, y_train)

    print("训练完成")

    y_pred = crf.predict(X_test)

    labels = list(crf.classes_)
    labels.remove("O")

    print("\n===== Token 级别分类报告 =====")
    print(metrics.flat_classification_report(
        y_test,
        y_pred,
        labels=labels,
        digits=4
    ))

    entity_metrics, details = evaluate_entity_level(test_samples, y_pred)

    print("\n===== Entity 级别评估结果 =====")
    print(f"TP：{entity_metrics['tp']}")
    print(f"FP：{entity_metrics['fp']}")
    print(f"FN：{entity_metrics['fn']}")
    print(f"Precision：{entity_metrics['precision']}")
    print(f"Recall：{entity_metrics['recall']}")
    print(f"F1：{entity_metrics['f1']}")

    result_path = OUTPUT_DIR / "crf_resume_ner_eval_result.json"

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "entity_metrics": entity_metrics,
                "details": details
            },
            f,
            ensure_ascii=False,
            indent=2
        )
    model_path = OUTPUT_DIR / "crf_resume_ner_model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(crf, f)

    print(f"CRF 模型已保存到：{model_path}")
    print(f"\nCRF 评估结果已保存到：{result_path}")


if __name__ == "__main__":
    main()