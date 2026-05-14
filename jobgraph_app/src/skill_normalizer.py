
SKILL_ALIASES = {
    "NLP": [
        "NLP", "自然语言处理", "Natural Language Processing"
    ],

    "NER": [
        "NER", "命名实体识别", "实体识别", "Named Entity Recognition"
    ],

    "文本分类": [
        "文本分类", "Text Classification", "分类任务"
    ],

    "语义匹配": [
        "语义匹配", "文本匹配", "语义相似度", "Sentence Similarity"
    ],

    "问答系统": [
        "问答系统", "QA", "Question Answering", "知识库问答"
    ],

    "RAG": [
        "RAG", "检索增强生成", "Retrieval-Augmented Generation"
    ],

    "知识图谱": [
        "知识图谱", "Knowledge Graph", "KG", "Neo4j"
    ],

    "模型微调": [
        "模型微调", "大模型微调", "LoRA", "PEFT", "Prompt Tuning", "参数高效微调"
    ],

    "大模型": [
        "大模型", "大语言模型", "LLM", "Large Language Model"
    ],

    "Embedding": [
        "Embedding", "向量表示", "文本向量", "语义向量"
    ],

    "Reranker": [
        "Reranker", "重排序", "Cross Encoder", "Cross-Encoder"
    ],

    "向量数据库": [
        "向量数据库", "FAISS", "Milvus", "Chroma"
    ],

    "PyTorch": [
        "PyTorch", "torch"
    ],

    "Transformers": [
        "Transformers", "Transformer", "HuggingFace", "Hugging Face"
    ],

    "FastAPI": [
        "FastAPI"
    ],

    "Python": [
        "Python"
    ],

    "SQL": [
        "SQL"
    ],

    "Excel": [
        "Excel"
    ],

    "数据清洗": [
        "数据清洗", "数据预处理"
    ],

    "数据可视化": [
        "数据可视化", "可视化分析"
    ],

    "统计分析": [
        "统计分析", "统计学"
    ],

    "机器学习": [
        "机器学习", "Machine Learning"
    ],

    "分类模型": [
        "分类模型", "分类算法"
    ],

    "聚类模型": [
        "聚类模型", "聚类算法"
    ]
}


def build_alias_to_standard():
    alias_to_standard = {}

    for standard_skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            alias_to_standard[alias.lower()] = standard_skill

    return alias_to_standard


ALIAS_TO_STANDARD = build_alias_to_standard()


def normalize_skill(skill: str) -> str:
    """
    将技能别名统一映射为标准技能名。
    """
    return ALIAS_TO_STANDARD.get(skill.lower(), skill)


def normalize_skills(skills):
    """
    批量归一化技能列表。
    """
    normalized = set()

    for skill in skills:
        normalized.add(normalize_skill(skill))

    return normalized


if __name__ == "__main__":
    test_skills = [
        "命名实体识别", "NER", "大模型微调", "LoRA",
        "Neo4j", "知识图谱", "FAISS", "向量数据库"
    ]

    print("原始技能：")
    print(test_skills)

    print("\n归一化后：")
    print(normalize_skills(test_skills))