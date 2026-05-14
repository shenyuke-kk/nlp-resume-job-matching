# HSE Resume-JD Supervised Matching 实验报告

## 一、实验说明

本实验基于 HSE Hackathon Resume-Job Matching 数据集，使用 resume_text 与 job_text 构造匹配特征，并训练监督式分类模型预测 Invitation / Rejection。

## 二、模型对比结果

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.45 | 0.1514 | 0.6357 | 0.2445 | 0.5509 | 0.1847 |
| RandomForest | 0.747 | 0.1576 | 0.1857 | 0.1705 | 0.4988 | 0.1706 |

## 三、实验结论

当前 ROC-AUC 最高的模型是：**LogisticRegression**，ROC-AUC = **0.5509**。

相比单纯 TF-IDF 相似度，监督式模型能够综合多个文本匹配特征，更适合用于真实 Resume-JD 匹配标签预测。后续可以进一步引入技能抽取、学历要求、工作经验、地区、薪资等结构化特征。