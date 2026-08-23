# Model card

## Intended use

- 数学建模竞赛复盘；
- 机器学习课程、作品集或方法演示；
- 探索性比较不同分类器在公开表格数据上的表现。

## Out-of-scope use

- 临床诊断、治疗或分诊；
- 对真实患者自动给出医学建议；
- 在未获得授权的情况下处理或发布个人医疗信息；
- 使用独立数据集的行号拼接来推断患者共病。

## Tasks

| Track | Default target | Meaning |
|---|---|---|
| Stroke | `stroke` | 是否发生过中风 |
| Heart disease | `HeartDisease` | 心脏病二元标签 |
| Cirrhosis cohort | processed `Status` | 肝硬化队列中的死亡 vs. 其他结局 |
| Multilabel | `HeartDisease`, `Stroke`, `Cirrhosis` | 仅适用于同一患者的联合标签 |

## Data limitations

- 三个公开数据集来自不同队列，样本选择、特征定义和测量条件不同；
- 中风数据类别高度不平衡；
- 肝硬化队列样本量较小且包含删失；将删失作为“非死亡”仅适合演示性二分类，不等价于生存分析；
- 仓库不随附原始 CSV，论文报告指标尚未由整理版代码复现；
- 多标签流程需要额外的合法患者级数据。

## Metrics

单病脚本输出 ROC-AUC、Accuracy、Balanced Accuracy、Precision、Recall、Specificity 和 F1。多标签脚本输出逐标签指标、宏平均 F1、Hamming Loss、样本平均 Jaccard 与 Subset Accuracy。

在医疗类别不平衡场景中，不应只报告 Accuracy；应同时查看 Recall/Sensitivity、Specificity、Precision、PR-AUC、校准和置信区间。

## Ethical and privacy considerations

- 仅使用已获授权或公开许可的数据；
- 删除姓名、联系方式、证件号码、精确地址等直接标识符；
- 小样本亚组仍可能被重新识别，应遵循最小化收集与最小化发布原则；
- 输出概率不代表临床确诊，不能替代医生判断。
