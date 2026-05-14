from pathlib import Path


CSV_PATH = Path(r"E:\project\nlp_job_graphrag\datasets\hse_hackathon\train.csv")


def main():
    print("文件路径：", CSV_PATH)
    print("文件大小 MB：", round(CSV_PATH.stat().st_size / 1024 / 1024, 2))

    print("\n===== 原始前 5 行预览 =====")

    with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
        for i in range(1, 6):
            line = f.readline()

            if not line:
                break

            print(f"\n第 {i} 行长度：{len(line)}")
            print("逗号数量：", line.count(","))
            print("分号数量：", line.count(";"))
            print("Tab 数量：", line.count("\t"))
            print("内容预览：")
            print(line[:1500])


if __name__ == "__main__":
    main()