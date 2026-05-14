# HSE Resume-JD Matching 真实匹配评估报告

## 一、实验数据

本实验使用 HSE Hackathon Resume-Job Matching 数据集构造 Resume-JD 成对匹配样本。

- 样本数：5000
- 正样本 Invitation / Приглашение：702
- 负样本 Rejection / Отказ：4298

标签定义：

| 标签 | 含义 | 数值 |
|---|---|---:|
| Приглашение | 邀请 | 1 |
| Отказ | 拒绝 | 0 |

---

## 二、匹配方法

当前实验使用字符级 TF-IDF + Cosine Similarity 作为轻量匹配 baseline。

由于 HSE 数据集为俄语数据，字符级 n-gram 方法不依赖分词器，能够作为跨语言文本匹配的基础 baseline。

---

## 三、评估结果

| 指标 | 数值 |
|---|---:|
| Accuracy | 0.1578 |
| Precision | 0.1426 |
| Recall | 0.9972 |
| F1 | 0.2495 |
| ROC-AUC | 0.5068 |
| Average Precision | 0.1405 |
| Best Threshold | 0.00289 |
| 正样本平均匹配分 | 0.1161 |
| 负样本平均匹配分 | 0.1161 |

---

## 四、实验结论

该实验用于验证匹配分是否能够区分 Invitation 和 Rejection 样本。

如果 ROC-AUC 高于 0.5，说明当前匹配分对真实招聘响应有一定区分能力；如果接近 0.5，则说明单纯 TF-IDF 相似度不足以表达真实招聘匹配关系，后续需要引入技能抽取、岗位经验要求、学历要求、语义向量模型或学习型匹配模型。

---

## 五、后续改进方向

1. 引入英文 / 多语言技能词典，计算技能重合分；
2. 使用 Sentence-BERT / BGE / multilingual embedding 计算深度语义相似度；
3. 加入学历、经验、薪资、地区等结构化特征；
4. 使用 LogisticRegression / XGBoost 训练监督式匹配模型；
5. 使用 nDCG@K、MRR、Recall@K 评估排序效果。
