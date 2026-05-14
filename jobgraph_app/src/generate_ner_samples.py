import json
import random
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
LABEL_RAW_DIR = BASE_DIR / "data" / "label_raw"

MANUAL_PATH = LABEL_RAW_DIR / "ner_samples.jsonl"
OUTPUT_PATH = LABEL_RAW_DIR / "ner_samples_all.jsonl"


SKILLS = [
    "Python", "PyTorch", "Transformers", "BERT", "LoRA",
    "RAG", "文本分类", "命名实体识别", "NER", "语义匹配",
    "问答系统", "知识图谱", "大模型微调", "Prompt Engineering",
    "Embedding", "Reranker"
]

TOOLS = [
    "FastAPI", "FAISS", "Neo4j", "Streamlit", "Docker",
    "LangChain", "HuggingFace", "Git", "VS Code"
]

PROJECTS = [
    "GraphRAG 简历岗位匹配系统",
    "校园二手交易智能体",
    "nanoGPT LoRA 微调项目",
    "中文知识图谱问答系统",
    "招聘岗位语义匹配系统",
    "RAG 文档问答系统"
]


def make_entity(text, label):
    return {
        "text": text,
        "label": label
    }


def generate_sample():
    template_id = random.randint(1, 6)

    if template_id == 1:
        skill1, skill2, skill3 = random.sample(SKILLS, 3)
        text = f"熟悉 {skill1}、{skill2} 和 {skill3}，能够独立完成 NLP 算法研发。"
        entities = [
            make_entity(skill1, "SKILL"),
            make_entity(skill2, "SKILL"),
            make_entity(skill3, "SKILL")
        ]

    elif template_id == 2:
        tool1, tool2 = random.sample(TOOLS, 2)
        project = random.choice(PROJECTS)
        text = f"在 {project} 中使用 {tool1} 和 {tool2} 完成系统开发。"
        entities = [
            make_entity(project, "PROJECT"),
            make_entity(tool1, "TOOL"),
            make_entity(tool2, "TOOL")
        ]

    elif template_id == 3:
        skill1, skill2 = random.sample(SKILLS, 2)
        tool = random.choice(TOOLS)
        text = f"岗位要求掌握 {skill1} 和 {skill2}，熟悉 {tool} 者优先。"
        entities = [
            make_entity(skill1, "SKILL"),
            make_entity(skill2, "SKILL"),
            make_entity(tool, "TOOL")
        ]

    elif template_id == 4:
        project = random.choice(PROJECTS)
        skill1, skill2 = random.sample(SKILLS, 2)
        text = f"参与 {project}，主要负责 {skill1} 模块和 {skill2} 模块。"
        entities = [
            make_entity(project, "PROJECT"),
            make_entity(skill1, "SKILL"),
            make_entity(skill2, "SKILL")
        ]

    elif template_id == 5:
        skill1, skill2, skill3 = random.sample(SKILLS, 3)
        text = f"候选人具备 {skill1}、{skill2}、{skill3} 相关项目经验。"
        entities = [
            make_entity(skill1, "SKILL"),
            make_entity(skill2, "SKILL"),
            make_entity(skill3, "SKILL")
        ]

    else:
        project = random.choice(PROJECTS)
        tool = random.choice(TOOLS)
        skill = random.choice(SKILLS)
        text = f"基于 {tool} 实现 {project}，并对 {skill} 效果进行评估。"
        entities = [
            make_entity(tool, "TOOL"),
            make_entity(project, "PROJECT"),
            make_entity(skill, "SKILL")
        ]

    return {
        "text": text,
        "entities": entities
    }


def read_manual_samples(path):
    samples = []

    if not path.exists():
        return samples

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                samples.append(json.loads(line))

    return samples


def main():
    random.seed(42)
    LABEL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    manual_samples = read_manual_samples(MANUAL_PATH)

    auto_samples = []
    seen_texts = set(item["text"] for item in manual_samples)

    while len(auto_samples) < 100:
        sample = generate_sample()

        if sample["text"] not in seen_texts:
            auto_samples.append(sample)
            seen_texts.add(sample["text"])

    all_samples = manual_samples + auto_samples

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print("样本生成完成")
    print(f"人工样本数：{len(manual_samples)}")
    print(f"自动生成样本数：{len(auto_samples)}")
    print(f"总样本数：{len(all_samples)}")
    print(f"输出文件：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()