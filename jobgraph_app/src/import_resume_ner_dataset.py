from pathlib import Path


SOURCE_DIR = Path(r"E:\project\nlp_job_graphrag\datasets\resume_ner")
TARGET_DIR = Path(r"E:\project\nlp_job_graphrag\jobgraph_app\data\processed_resume_ner")


FILES = {
    "train.txt": "train.bio",
    "dev.txt": "dev.bio",
    "test.txt": "test.bio",
}


def normalize_conll_file(source_path: Path, target_path: Path):
    """
    将 resume_ner 原始 CoNLL 文件转换为本项目统一的 .bio 文件。
    原始格式：
        字 标签

    输出格式：
        字 标签

    空行用于分隔样本。
    """
    sentence_count = 0
    token_count = 0
    label_set = set()
    has_token = False

    with open(source_path, "r", encoding="utf-8") as fin, \
            open(target_path, "w", encoding="utf-8") as fout:

        for line in fin:
            line = line.rstrip("\n")

            if not line.strip():
                if has_token:
                    fout.write("\n")
                    sentence_count += 1
                    has_token = False
                continue

            parts = line.split()

            if len(parts) != 2:
                continue

            token, label = parts
            fout.write(f"{token} {label}\n")

            token_count += 1
            label_set.add(label)
            has_token = True

        if has_token:
            fout.write("\n")
            sentence_count += 1

    return {
        "source": str(source_path),
        "target": str(target_path),
        "sentence_count": sentence_count,
        "token_count": token_count,
        "labels": sorted(label_set),
    }


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    print("===== 开始导入 resume_ner 数据集 =====")

    all_labels = set()

    for src_name, tgt_name in FILES.items():
        source_path = SOURCE_DIR / src_name
        target_path = TARGET_DIR / tgt_name

        if not source_path.exists():
            raise FileNotFoundError(f"找不到文件：{source_path}")

        info = normalize_conll_file(source_path, target_path)

        all_labels.update(info["labels"])

        print("\n文件导入完成：")
        print(f"源文件：{info['source']}")
        print(f"目标文件：{info['target']}")
        print(f"样本数：{info['sentence_count']}")
        print(f"Token 数：{info['token_count']}")
        print(f"标签数：{len(info['labels'])}")
        print(f"标签集合：{info['labels']}")

    print("\n===== 全部导入完成 =====")
    print(f"输出目录：{TARGET_DIR}")
    print(f"总标签集合：{sorted(all_labels)}")


if __name__ == "__main__":
    main()