# HSE Resume-JD Structured Matching 实验报告

## 一、实验说明

本实验基于 HSE Hackathon Resume-Job Matching 数据集，在文本相似度之外加入岗位名称、技能、学历、薪资、地区、经验等结构化匹配特征，训练监督式模型预测 Invitation / Rejection。

## 二、使用特征

- title_sim
- hard_skill_sim
- skill_sim
- soft_skill_sim
- education_sim
- full_text_sim
- location_sim
- salary_overlap
- cv_experience
- resume_len
- job_len
- len_ratio

## 三、模型对比结果

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression-Structured | 0.53 | 0.1534 | 0.5214 | 0.237 | 0.5205 | 0.1676 |
| RandomForest-Structured | 0.774 | 0.2208 | 0.2429 | 0.2313 | 0.5618 | 0.2053 |

## 四、实验结论

当前 ROC-AUC 最高的模型是：**RandomForest-Structured**，ROC-AUC = **0.5618**。

相比单纯 TF-IDF 文本相似度，结构化特征能够更贴近真实招聘匹配逻辑。后续可以继续加入更细粒度的技能抽取、多语言向量模型和学习排序方法。