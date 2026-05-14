import pickle
from pathlib import Path

from train_crf_ner_resume import char_features, bio_to_entities


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "crf_resume_ner_model.pkl"


LABEL_NAME_MAP = {
    "NAME": "姓名",
    "CONT": "国籍",
    "EDU": "教育背景",
    "LOC": "地名",
    "ORG": "组织机构",
    "PRO": "专业",
    "RACE": "民族",
    "TITLE": "职称",
}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{MODEL_PATH}\n"
            f"请先运行 python train_crf_ner_resume.py 训练并保存模型。"
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    return model


def text_to_features(text: str):
    chars = list(text)

    features = [
        char_features(chars, i)
        for i in range(len(chars))
    ]

    return chars, features


def predict_text(model, text: str):
    chars, features = text_to_features(text)

    pred_labels = model.predict_single(features)

    entities = bio_to_entities(chars, pred_labels)

    results = []

    for start, end, entity_type, entity_text in sorted(entities):
        results.append({
            "entity": entity_text,
            "type": entity_type,
            "type_name": LABEL_NAME_MAP.get(entity_type, entity_type),
            "start": start,
            "end": end
        })

    return pred_labels, results


def print_prediction(text, labels, entities):
    print("\n===== 输入文本 =====")
    print(text)

    print("\n===== 字符级标签预测 =====")
    for ch, label in zip(text, labels):
        print(f"{ch}\t{label}")

    print("\n===== 抽取实体 =====")

    if not entities:
        print("未识别到实体")
        return

    for item in entities:
        print(
            f"实体：{item['entity']}，"
            f"类型：{item['type']}（{item['type_name']}），"
            f"位置：{item['start']}-{item['end']}"
        )


def main():
    model = load_model()

    examples = [
        "张三，中国国籍，硕士研究生，毕业于北京大学计算机科学与技术专业。",
        "李明，汉族，高级工程师，曾任清华大学人工智能研究院研究员。",
        "王芳，博士，教授，现任浙江大学软件学院教师。",
        "赵强，男，1968年出生，工学博士，北京航空航天大学教授。"
    ]

    print("===== 默认样例预测 =====")

    for text in examples:
        labels, entities = predict_text(model, text)
        print_prediction(text, labels, entities)
        print("\n" + "=" * 80)

    print("\n===== 交互式预测 =====")
    print("请输入一段简历文本，输入 exit 退出。")

    while True:
        text = input("\n请输入文本：").strip()

        if text.lower() in ["exit", "quit", "q"]:
            print("已退出")
            break

        if not text:
            continue

        labels, entities = predict_text(model, text)
        print_prediction(text, labels, entities)


if __name__ == "__main__":
    main()