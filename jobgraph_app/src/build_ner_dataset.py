import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "label_raw" / "ner_samples_all.jsonl"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


def label_text(text, entities):
    labels = ["O"] * len(text)

    for entity in entities:
        entity_text = entity["text"]
        entity_label = entity["label"]

        start = 0

        while True:
            idx = text.find(entity_text, start)

            if idx == -1:
                break

            end = idx + len(entity_text)

            # 如果这段文本还没有被标注，就进行 BIO 标注
            if all(labels[i] == "O" for i in range(idx, end)):
                labels[idx] = f"B-{entity_label}"

                for i in range(idx + 1, end):
                    labels[i] = f"I-{entity_label}"

            start = end

    return labels


def read_jsonl(path):
    samples = []

    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            text = item["text"]
            entities = item.get("entities", [])

            labels = label_text(text, entities)

            if len(text) != len(labels):
                raise ValueError(f"第 {line_num} 行文本长度和标签长度不一致")

            samples.append({
                "text": text,
                "labels": labels
            })

    return samples


def write_bio(samples, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            text = sample["text"]
            labels = sample["labels"]

            for char, label in zip(text, labels):
                f.write(f"{char} {label}\n")

            f.write("\n")


def split_dataset(samples):
    random.seed(42)
    random.shuffle(samples)

    n = len(samples)

    if n < 3:
        return samples, [], []

    train_end = int(n * 0.8)
    dev_end = int(n * 0.9)

    train_samples = samples[:train_end]
    dev_samples = samples[train_end:dev_end]
    test_samples = samples[dev_end:]

    return train_samples, dev_samples, test_samples


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = read_jsonl(RAW_PATH)

    train_samples, dev_samples, test_samples = split_dataset(samples)

    write_bio(train_samples, OUTPUT_DIR / "train.bio")
    write_bio(dev_samples, OUTPUT_DIR / "dev.bio")
    write_bio(test_samples, OUTPUT_DIR / "test.bio")

    print("NER 数据集构建完成")
    print(f"总样本数：{len(samples)}")
    print(f"训练集：{len(train_samples)}")
    print(f"验证集：{len(dev_samples)}")
    print(f"测试集：{len(test_samples)}")
    print(f"输出目录：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()