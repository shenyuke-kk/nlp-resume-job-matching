import json
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report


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
        "position": i,
        "is_first": i == 0,
        "is_last": i == len(chars) - 1,
    }

    if i > 0:
        prev_ch = chars[i - 1]
        features.update({
            "prev_char": prev_ch,
            "prev_is_chinese": is_chinese_char(prev_ch),
            "bigram_prev": prev_ch + ch,
        })
    else:
        features["BOS"] = True

    if i < len(chars) - 1:
        next_ch = chars[i + 1]
        features.update({
            "next_char": next_ch,
            "next_is_chinese": is_chinese_char(next_ch),
            "bigram_next": ch + next_ch,
        })
    else:
        features["EOS"] = True

    return features


def build_features_and_labels(samples):
    X = []
    y = []

    for sample in samples:
        chars = sample["chars"]
        labels = sample["labels"]

        for i in range(len(chars)):
            X.append(char_features(chars, i))
            y.append(labels[i])

    return X, y


def predict_samples(model, samples):
    pred_samples = []

    for sample in samples:
        chars = sample["chars"]
        X = [char_features(chars, i) for i in range(len(chars))]
        pred_labels = model.predict(X).tolist()

        pred_samples.append({
            "chars": chars,
            "gold_labels": sample["labels"],
            "pred_labels": pred_labels
        })

    return pred_samples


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


def evaluate_entity_level(pred_samples):
    total_tp = 0
    total_fp = 0
    total_fn = 0

    details = []

    for idx, sample in enumerate(pred_samples, start=1):
        chars = sample["chars"]

        gold_entities = bio_to_entities(chars, sample["gold_labels"])
        pred_entities = bio_to_entities(chars, sample["pred_labels"])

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

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "sample_count": len(pred_samples),
    }

    return metrics, details


def save_predictions(pred_samples, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in pred_samples:
            chars = sample["chars"]
            gold_labels = sample["gold_labels"]
            pred_labels = sample["pred_labels"]

            text = "".join(chars)
            f.write(f"文本：{text}\n")
            f.write("char\tgold\tpred\n")

            for ch, gold, pred in zip(chars, gold_labels, pred_labels):
                f.write(f"{ch}\t{gold}\t{pred}\n")

            f.write("\n" + "=" * 60 + "\n\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_samples = read_bio_file(DATA_DIR / "train.bio")
    dev_samples = read_bio_file(DATA_DIR / "dev.bio")
    test_samples = read_bio_file(DATA_DIR / "test.bio")

    print("===== 数据集信息 =====")
    print(f"训练集样本数：{len(train_samples)}")
    print(f"验证集样本数：{len(dev_samples)}")
    print(f"测试集样本数：{len(test_samples)}")

    X_train, y_train = build_features_and_labels(train_samples)
    X_test, y_test = build_features_and_labels(test_samples)

    model = Pipeline([
        ("vectorizer", DictVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=300,
            class_weight="balanced",
            solver="lbfgs"
        ))
    ])

    print("\n===== 开始训练 sklearn NER baseline =====")
    model.fit(X_train, y_train)
    print("训练完成")

    y_pred = model.predict(X_test)

    print("\n===== Token 级别分类报告 =====")
    print(classification_report(y_test, y_pred, zero_division=0))

    pred_samples = predict_samples(model, test_samples)
    entity_metrics, details = evaluate_entity_level(pred_samples)

    print("\n===== Entity 级别评估结果 =====")
    print(f"TP：{entity_metrics['tp']}")
    print(f"FP：{entity_metrics['fp']}")
    print(f"FN：{entity_metrics['fn']}")
    print(f"Precision：{entity_metrics['precision']}")
    print(f"Recall：{entity_metrics['recall']}")
    print(f"F1：{entity_metrics['f1']}")

    result_path = OUTPUT_DIR / "sklearn_resume_ner_eval_result.json"
    pred_path = OUTPUT_DIR / "sklearn_resume_ner_predictions.txt"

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

    save_predictions(pred_samples, pred_path)

    print(f"\n评估结果已保存到：{result_path}")
    print(f"预测详情已保存到：{pred_path}")


if __name__ == "__main__":
    main()