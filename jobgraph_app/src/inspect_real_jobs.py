import pandas as pd
from pathlib import Path


CSV_PATH = Path(r"E:\project\nlp_job_graphrag\datasets\real_jobs\job_title_des.csv")


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    print("===== CSV 基本信息 =====")
    print("文件路径：", CSV_PATH)
    print("数据形状：", df.shape)

    print("\n===== 列名 =====")
    print(df.columns.tolist())

    print("\n===== 前 5 行 =====")
    print(df.head())

    print("\n===== 每列缺失值数量 =====")
    print(df.isna().sum())


if __name__ == "__main__":
    main()