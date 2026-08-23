# Methodology and reproducibility notes

本文件记录整理过程中发现的目标定义、复现边界和代码修正。它不是对参赛工作的否定，而是为了让仓库在答辩、面试或后续研究中经得起追问。

## 1. What changed

### Portable paths

原脚本中的 `C:/Users/21628/PyCharmMiscProject/城市数据/` 已全部替换为基于仓库根目录的相对路径。脚本也支持 `--input`、`--raw-dir` 或 `--output-dir` 覆盖默认位置。

### Training-only transformations

原预处理脚本在完整数据集上标准化，再划分训练集和测试集，会让测试集分布信息进入训练过程。整理版只做基础清洗并保存；插补、编码和缩放由 scikit-learn `Pipeline` 在训练集上拟合。

### SMOTE placement

SMOTE 只能作用于训练集。整理版先划分训练/测试集，再对训练集拟合预处理器和 SMOTE；测试集保持原始类别比例。

### Reproducible outputs

所有随机模型使用固定 `random_state=42`。评估结果写入 CSV，图表写入 `results/figures/`，不再只依赖终端输出。

## 2. Model count discrepancy

论文正文写“12 种机器学习方法”，但原附录模型字典包含 11 个候选器：

1. Logistic Regression
2. SVM-RBF
3. SVM-Linear
4. Random Forest
5. Decision Tree
6. AdaBoost
7. Gradient Boosting
8. KNN
9. Gaussian Naive Bayes
10. MLP Neural Network
11. Soft Voting

整理版补充 `ExtraTreesClassifier` 作为第 12 个模型。论文中的历史 AUC 仍来自原实验，不能归因于新增模型。

## 3. Cirrhosis target definition

公开的 UCI Cirrhosis Patient Survival Prediction 数据集只包含已经进入肝硬化队列的患者。其 `Status` 取值为：

- `D`：死亡；
- `C`：删失；
- `CL`：因肝移植删失。

因此，以 `Status` 为目标训练的是肝硬化患者结局/死亡风险模型，而不是“是否患肝硬化”的诊断模型。整理版在预处理时将 `D` 映射为 `1`、其他状态映射为 `0`，并在文件名和文档中说明这一边界。

不能把 Bilirubin、Albumin、Stage 等变量按照阈值生成 `Cirrhosis` 标签后，又使用同一组变量预测该标签；那会形成标签定义与特征之间的循环，并高估性能。

## 4. Patient alignment and comorbidity

原多标签脚本执行了以下操作：

1. 取三个独立数据集的最小样本数；
2. 按当前行号截取；
3. 把第 `i` 行心脏病记录、第 `i` 行中风记录和第 `i` 行肝硬化记录视为同一患者；
4. 计算标签相关性与共病组合。

三个来源没有共同患者 ID，这种行号对齐没有医学或统计依据，会制造虚假的患者级组合。因此：

- 原论文报告的多标签指标保留为历史结果；
- 整理版不会自动拼接三个单病数据集；
- `05_multilabel_prediction.py` 只接受真正的患者级联合表；
- 若没有联合队列，可分别训练三种单病模型，但不能声称已经验证共病相关性。

## 5. Evaluation design

整理版单病脚本采用：

- 固定 80/20 分层拆分；
- 统一的数据预处理管线；
- ROC-AUC、Accuracy、Balanced Accuracy、Precision、Recall/Sensitivity、Specificity 与 F1；
- 12 个候选模型在同一测试集上比较。

如果用于正式论文或高风险决策，建议进一步采用：

- 分层重复交叉验证；
- 嵌套交叉验证进行调参；
- 概率校准与校准曲线；
- Bootstrap 置信区间；
- 时间外或机构外验证；
- 对性别、年龄等亚组进行公平性评估。

## 6. Interpretation boundary

Spearman 相关描述单调关联，不证明因果关系。模型的特征重要性也不能直接解释为医学风险机制。所有结果需要结合队列设计、变量测量方式和临床知识审查。
