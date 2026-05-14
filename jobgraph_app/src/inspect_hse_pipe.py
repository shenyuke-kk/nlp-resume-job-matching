from pathlib import Path
import pandas as pd


CSV_PATH = Path(r"E:\project\nlp_job_graphrag\datasets\hse_hackathon\train.csv")


def main():
    df = pd.read_csv(
        CSV_PATH,
        sep="|",
        engine="python",
        nrows=5
    )

    print("===== 读取成功 =====")
    print("数据形状：", df.shape)

    print("\n===== 列名 =====")
    for col in df.columns:
        print(col)

    print("\n===== 前 5 行关键字段 =====")
    key_cols = [
        "idCv",
        "idVacancy",
        "cv_status",
        "positionName",
        "vacancyName",
        "hardSkills_cv",
        "hardSkills_vacancy",
        "skills_cv",
        "skills_vacancy",
        "qualifications",
        "responsibilities",
        "positionRequirements",
    ]

    exist_cols = [col for col in key_cols if col in df.columns]
    print(df[exist_cols].head())

    print("\n===== cv_status 分布预览 =====")
    print(df["cv_status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()