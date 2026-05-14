from pathlib import Path


SKILL_WORDS = [
    # 编程与深度学习
    "Python", "PyTorch", "Transformers", "BERT", "LoRA",
    "NLP", "FastAPI", "Docker", "Git", "VS Code",

    # NLP 任务
    "文本分类", "命名实体识别", "NER", "语义匹配",
    "问答系统", "知识图谱", "信息抽取", "关系抽取",

    # RAG / 大模型应用
    "RAG", "大模型", "大语言模型", "大模型微调", "模型微调",
    "Prompt Engineering", "Prompt Tuning", "Embedding",
    "Reranker", "LangChain", "向量数据库", "FAISS", "Neo4j",

    # 训练与评估
    "token classification", "seqeval", "Trainer",
    "Precision", "Recall", "F1", "MRR", "Recall@K",

    # 数据分析方向
    "SQL", "Excel", "数据清洗", "数据可视化", "统计分析",
    "机器学习", "分类模型", "聚类模型", "数据分析报告"
]


PROJECT_WORDS = [
    "nanoGPT", "LoRA 微调实验", "校园二手交易智能体",
    "RAG 问答系统", "知识图谱项目"
]


def read_text(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def extract_skills(text: str):
    result = []
    lower_text = text.lower()

    for skill in SKILL_WORDS:
        if skill.lower() in lower_text:
            result.append(skill)

    return sorted(set(result))


def extract_projects(text: str):
    result = []

    for project in PROJECT_WORDS:
        if project in text:
            result.append(project)

    return sorted(set(result))


def extract_entities(text: str):
    return {
        "skills": extract_skills(text),
        "projects": extract_projects(text)
    }


if __name__ == "__main__":
    print("程序开始运行")

    resume_text = read_text("../data/raw/resume_01.txt")
    job_text = read_text("../data/raw/job_nlp_01.txt")

    print("\n===== 简历原文 =====")
    print(resume_text)

    print("\n===== 岗位原文 =====")
    print(job_text)

    print("\n===== 简历实体抽取结果 =====")
    print(extract_entities(resume_text))

    print("\n===== 岗位实体抽取结果 =====")
    print(extract_entities(job_text))