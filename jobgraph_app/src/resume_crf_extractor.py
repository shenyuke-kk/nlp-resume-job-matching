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


MAX_ENTITY_LEN = {
    "NAME": 6,
    "CONT": 10,
    "EDU": 12,
    "LOC": 20,
    "ORG": 30,
    "PRO": 20,
    "RACE": 8,
    "TITLE": 20,
}


NOISY_WORDS = [
    "Python", "PyTorch", "Transformers", "BERT", "LoRA", "RAG",
    "FastAPI", "FAISS", "Neo4j", "NER", "Trainer", "seqeval",
    "token classification", "项目经历", "技能", "求职方向"
]


def load_crf_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"没有找到模型文件：{MODEL_PATH}\n"
            f"请先运行 python train_crf_ner_resume.py"
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    return model


def extract_basic_info_text(text: str) -> str:
    """
    只截取简历中的基本信息部分，避免把技能和项目经历丢给 CRF。
    """
    stop_markers = [
        "技能：", "技能:",
        "项目经历：", "项目经历:",
        "项目经验：", "项目经验:",
        "实习经历：", "实习经历:",
        "工作经历：", "工作经历:",
    ]

    cut_positions = []

    for marker in stop_markers:
        idx = text.find(marker)
        if idx != -1:
            cut_positions.append(idx)

    if cut_positions:
        return text[:min(cut_positions)]

    return text[:300]


def is_noisy_entity(entity_text: str, entity_type: str) -> bool:
    """
    过滤明显不合理的实体。
    """
    if not entity_text.strip():
        return True

    if "\n" in entity_text:
        return True

    if len(entity_text) > MAX_ENTITY_LEN.get(entity_type, 30):
        return True

    for word in NOISY_WORDS:
        if word.lower() in entity_text.lower():
            return True

    # 组织机构如果大部分都是英文字符，通常不是中文学校/机构
    if entity_type == "ORG":
        ascii_count = sum(1 for ch in entity_text if ch.isascii())
        if len(entity_text) > 0 and ascii_count / len(entity_text) > 0.4:
            return True

    return False


def predict_line(model, line: str, offset: int = 0):
    chars = list(line)

    if not chars:
        return []

    features = [
        char_features(chars, i)
        for i in range(len(chars))
    ]

    pred_labels = model.predict_single(features)
    entities = bio_to_entities(chars, pred_labels)

    results = []

    for start, end, entity_type, entity_text in sorted(entities):
        if is_noisy_entity(entity_text, entity_type):
            continue

        type_name = LABEL_NAME_MAP.get(entity_type, entity_type)

        results.append({
            "text": entity_text,
            "type": entity_type,
            "type_name": type_name,
            "start": start + offset,
            "end": end + offset,
        })

    return results


def extract_resume_entities_by_crf(text: str):
    model = load_crf_model()

    basic_text = extract_basic_info_text(text)

    result = {}
    offset = 0

    for line in basic_text.splitlines():
        line = line.strip()

        if not line:
            offset += 1
            continue

        line_results = predict_line(model, line, offset=offset)

        for item in line_results:
            entity_type = item["type"]

            if entity_type not in result:
                result[entity_type] = []

            result[entity_type].append(item)

        offset += len(line) + 1

    return result


if __name__ == "__main__":
    text = """姓名：沈玉科
国籍：中国
学历：本科
毕业院校：某某大学数学与统计学院
专业：数学与应用数学
求职方向：NLP算法实习生

技能：
Python、PyTorch、Transformers、BERT、LoRA、RAG、FastAPI、FAISS、Neo4j。
"""

    entities = extract_resume_entities_by_crf(text)

    print("===== CRF 简历结构化实体抽取结果 =====")
    for entity_type, items in entities.items():
        print(entity_type, items)