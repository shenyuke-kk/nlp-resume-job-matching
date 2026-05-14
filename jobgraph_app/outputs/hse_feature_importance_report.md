# HSE Resume-JD Matching 特征重要性分析

## 一、实验说明

本实验基于 HSE Resume-JD Matching 数据集，使用 RandomForest-Structured 模型分析各结构化匹配特征的重要性。

## 二、特征重要性排序

| 排名 | 特征 | 重要性 |
|---:|---|---:|
| 1 | job_len | 0.1665 |
| 2 | resume_len | 0.1638 |
| 3 | full_text_sim | 0.1588 |
| 4 | len_ratio | 0.1534 |
| 5 | cv_experience | 0.1164 |
| 6 | location_sim | 0.0849 |
| 7 | title_sim | 0.0732 |
| 8 | education_sim | 0.0597 |
| 9 | salary_overlap | 0.0182 |
| 10 | hard_skill_sim | 0.0028 |
| 11 | skill_sim | 0.0022 |
| 12 | soft_skill_sim | 0.0001 |

## 三、结论

特征重要性可以用于解释模型主要依赖哪些信息进行 Resume-JD 匹配判断。如果文本长度、地区、薪资等特征权重较高，而技能匹配特征权重较低，说明当前技能字段解析仍然不足，后续应增强技能抽取和技能归一化能力。
