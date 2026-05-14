from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text: str) -> str:
    """
    简单清洗文本，去掉多余空白。
    """
    return " ".join(text.split())


def compute_semantic_score(resume_text: str, job_text: str) -> float:
    """
    使用字符级 TF-IDF + 余弦相似度计算简历和岗位 JD 的语义相似度。

    说明：
    这是轻量版语义匹配 baseline，不需要下载大模型。
    后续可以升级为 BGE / Sentence-BERT embedding。
    """
    resume_text = clean_text(resume_text)
    job_text = clean_text(job_text)

    if not resume_text or not job_text:
        return 0.0

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=1
    )

    vectors = vectorizer.fit_transform([resume_text, job_text])
    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]

    return round(float(similarity) * 100, 2)


if __name__ == "__main__":
    resume = """
    熟悉 Python、PyTorch、Transformers，有 RAG、命名实体识别和文本分类项目经验。
    """

    job = """
    岗位要求熟悉 NLP 基础理论，掌握文本分类、命名实体识别、RAG 和 PyTorch。
    """

    score = compute_semantic_score(resume, job)
    print("语义相似度分：", score)