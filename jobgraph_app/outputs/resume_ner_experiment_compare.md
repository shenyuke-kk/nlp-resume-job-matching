# 真实中文简历 NER 实验对比

## 数据集信息

本实验使用 ModelScope `iic/resume_ner` 中文简历命名实体识别数据集。

- 训练集：3821 条
- 验证集：463 条
- 测试集：477 条
- 实体类型：CONT、EDU、LOC、NAME、ORG、PRO、RACE、TITLE

## Entity-level 实验结果

| 方法 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.2933 | 0.6061 | 0.3953 | 988 | 2381 | 642 |
| LinearSVC | 0.5341 | 0.784 | 0.6353 | 1278 | 1115 | 352 |
| CRF | 0.9426 | 0.9374 | 0.94 | 1528 | 93 | 102 |

## 实验结论

当前效果最好的方法是：**CRF**，Entity-level F1 = **0.94**。

实验结果显示：

1. LogisticRegression 作为字符级分类模型，能够学习部分局部特征，但缺乏序列约束，实体边界识别效果较弱。
2. LinearSVC 在高维稀疏字符特征下优于 LogisticRegression，Entity-level F1 明显提升。
3. CRF 能够建模 BIO 标签之间的转移关系，显著提升实体边界识别能力，最终 Entity-level F1 达到 0.94。

后续可以继续引入 BERT-CRF、DeepKE 或 GlobalPointer，利用预训练语言模型进一步增强语义表示能力。
