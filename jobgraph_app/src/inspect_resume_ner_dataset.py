from pathlib import Path


DATASET_DIR = Path(r"E:\project\nlp_job_graphrag\datasets\resume_ner")


def preview_file(file_path: Path, max_lines: int = 30):
    print("\n" + "=" * 80)
    print(f"文件：{file_path}")
    print(f"大小：{file_path.stat().st_size / 1024:.2f} KB")
    print("-" * 80)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                if i > max_lines:
                    break
                print(f"{i:03d}: {line.rstrip()}")
    except UnicodeDecodeError:
        try:
            with open(file_path, "r", encoding="gbk") as f:
                for i, line in enumerate(f, start=1):
                    if i > max_lines:
                        break
                    print(f"{i:03d}: {line.rstrip()}")
        except Exception as e:
            print(f"读取失败：{e}")
    except Exception as e:
        print(f"读取失败：{e}")


def main():
    if not DATASET_DIR.exists():
        print(f"数据目录不存在：{DATASET_DIR}")
        return

    print(f"数据目录：{DATASET_DIR}")
    print("\n===== 文件列表 =====")

    files = []

    for path in DATASET_DIR.rglob("*"):
        if path.is_file():
            files.append(path)
            print(path.relative_to(DATASET_DIR))

    print(f"\n文件总数：{len(files)}")

    print("\n===== 预览文本类文件 =====")

    text_suffixes = {
        ".txt", ".json", ".jsonl", ".csv", ".tsv",
        ".bio", ".conll", ".md"
    }

    for file_path in files:
        if file_path.suffix.lower() in text_suffixes:
            preview_file(file_path)


if __name__ == "__main__":
    main()