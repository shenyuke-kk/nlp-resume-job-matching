# NER Baseline 实验对比

| 方法 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Rule-based NER | 0.9091 | 1.0 | 0.9524 | 20 | 2 | 0 |
| Sklearn LogisticRegression NER | 0.5 | 0.697 | 0.5823 | 23 | 23 | 10 |

## 实验结论

当前 F1 最高的方法是：**Rule-based NER**，F1 = **0.9524**。

规则版 NER 依赖人工维护的领域词典，优点是实现简单、可解释性强；缺点是泛化能力有限。

sklearn 版 NER 使用字符上下文特征进行训练，能够学习部分上下文模式，但由于当前数据集规模较小，效果仍然受限。

后续可以使用 BERT-CRF、DeepKE 或 GlobalPointer 进一步提升实体识别效果。
