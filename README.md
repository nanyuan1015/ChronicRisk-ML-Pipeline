# 基于 Spearman 分析与多模型学习的慢性疾病风险预测

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Research Code](https://img.shields.io/badge/use-research%20only-brown)](docs/MODEL_CARD.md)

> 🏆 2025 第十五届亚太地区大学生数学建模竞赛（APMCM）B 题一等奖  
> 参赛编号：`apmcm25201637`

本项目围绕中风、心脏病与肝硬化队列，整理出一条从数据清洗、探索性分析、Spearman 秩相关、类别不平衡处理、12 个候选分类器对比，到患者级多标签建模的完整研究流程。仓库由参赛论文及原始分析脚本重构而成，重点改善了路径可移植性、训练/测试隔离、结果落盘与方法边界说明。

> [!IMPORTANT]
> 本仓库用于数学建模与机器学习研究，不构成医疗诊断工具。竞赛提供的三份 CSV 已纳入仓库；论文报告值和本仓库重新运行值分别列示，避免混淆。

## 项目亮点

- **稳健统计分析**：使用 Spearman 秩相关与 Bonferroni 多重校正，适配偏态、重尾与含异常值的医疗数据。
- **12 模型统一对比**：在论文原 11 个候选模型基础上补充 Extra Trees，使用同一数据拆分与指标口径比较 ROC-AUC、F1、灵敏度和特异度。
- **防止数据泄漏**：插补、编码、缩放与 SMOTE 仅在训练集上拟合，测试集保持独立。
- **患者级多标签接口**：不再把三个互不对应的数据集按行拼接；只有提供同一患者的三病标签时才运行共病模型。
- **可复现输出**：真实 CSV、生成图表和评估指标已整理到固定目录，并保留原处理版数据以便审计。

## 整理版复现实验

下表由仓库内原始 CSV 重新运行生成。所有模型使用同一组固定随机种子、80/20 分层拆分和训练集内预处理；数值是一次留出测试结果，不是交叉验证均值或临床外部验证。

| 任务 | 本次最优 ROC-AUC 模型 | ROC-AUC | Accuracy | Balanced Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| 中风 | Logistic Regression | 0.844 | 0.746 | 0.771 | 0.800 | 0.743 |
| 心脏病 | KNN | 0.950 | 0.913 | 0.911 | 0.931 | 0.890 |
| 肝硬化队列死亡结局 | Logistic Regression | 0.931 | 0.881 | 0.874 | 0.844 | 0.904 |

逐模型结果见 `results/metrics/model_comparison_*.csv`；SMOTE 检验见 [`results/metrics/smote_evaluation.csv`](results/metrics/smote_evaluation.csv)。

## 论文报告结果

以下数值来自参赛论文，用于与整理版复现实验对照。

| 任务 | 论文报告的最优模型 | ROC-AUC | 任务说明 |
|---|---:|---:|---|
| 中风 | Logistic Regression | 0.85 | 二分类风险预测 |
| 心脏病 | SVM-RBF / Voting | 0.94 | 二分类风险预测 |
| 肝硬化队列 | Gradient Boosting | 0.91 | 原脚本以 `Status` 预测死亡/生存结局 |

论文同时报告多标签 F1：心脏病 `0.95`、中风 `0.94`、肝硬化 `0.74`，宏平均 F1 `0.88`，Hamming Loss `0.07`。由于原实现将三个不同数据源按行对齐，这些共病指标不能视为真实患者级外部验证结果；本整理版已将这一流程替换为严格的患者级输入约束。

完整记录见 [`results/metrics/paper_reported_metrics.csv`](results/metrics/paper_reported_metrics.csv)。

## 结果展示

### 研究流程

![Research workflow](results/figures/paper_workflow.jpg)

### 中风模型 ROC 对比（整理版实跑）

![Stroke ROC comparison](results/figures/stroke_roc_comparison.png)

### 心脏病模型 ROC 对比（整理版实跑）

![Heart disease ROC comparison](results/figures/heart_roc_comparison.png)

### 肝硬化队列结局 ROC 对比（整理版实跑）

![Cirrhosis cohort ROC comparison](results/figures/cirrhosis_roc_comparison.png)

## 项目结构

```text
APMCM2025-Chronic-Disease-Prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   └── Bapmcm25201637.pdf
├── problem/
│   ├── APMCM2025_Problem_B.pdf
│   └── dataset_description_appendix.docx
├── data/
│   ├── README.md
│   ├── raw/                  # 竞赛原始 CSV
│   └── processed/
│       └── legacy/           # 原处理版，供审计对照
├── src/
│   ├── 01_preprocessing.py
│   ├── 02_eda_stroke.py
│   ├── 02_eda_heart.py
│   ├── 02_eda_cirrhosis.py
│   ├── 02_spearman_analysis.py
│   ├── 03_model_comparison_stroke.py
│   ├── 03_model_comparison_heart.py
│   ├── 03_model_comparison_cirrhosis.py
│   ├── 04_model_evaluation_smote.py
│   ├── 05_multilabel_prediction.py
│   └── 06_multilabel_visualization.py
├── results/
│   ├── figures/
│   └── metrics/
├── docs/
│   ├── METHODOLOGY_NOTES.md
│   ├── MODEL_CARD.md
│   └── SOURCE_MAPPING.md
└── scripts/
    └── verify_repository.py
```

## 快速开始

### 1. 创建环境

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 检查数据

压缩包已包含以下竞赛数据：

```text
data/raw/stroke.csv
data/raw/heart.csv
data/raw/cirrhosis.csv
```

运行 `01_preprocessing.py` 会从原始 CSV 重新生成默认处理版。用户提供的原处理版已单独保存在 `data/processed/legacy/`，不会被当成默认输入。

### 3. 运行单病流程

```bash
python src/01_preprocessing.py
python src/02_spearman_analysis.py

python src/03_model_comparison_stroke.py
python src/03_model_comparison_heart.py
python src/03_model_comparison_cirrhosis.py

python src/04_model_evaluation_smote.py
```

### 4. 运行患者级多标签流程（可选）

多标签输入必须是一张“每行对应同一患者”的表，并至少包含 `HeartDisease`、`Stroke`、`Cirrhosis` 三个二元标签。可从模板开始：

```text
data/processed/comorbidity_patient_level.template.csv
```

准备好 `data/processed/comorbidity_patient_level.csv` 后运行：

```bash
python src/05_multilabel_prediction.py
python src/06_multilabel_visualization.py
```

## 技术栈

| 类别 | 工具 |
|---|---|
| 数据处理 | Pandas, NumPy |
| 统计分析 | SciPy（Spearman） |
| 机器学习 | scikit-learn |
| 类别不平衡 | imbalanced-learn（SMOTE） |
| 可视化 | Matplotlib, Seaborn |

## 复现与方法说明

- 论文正文称比较“12 种模型”，原附录代码实际包含 11 种；整理版新增 `ExtraTreesClassifier`，使候选模型数达到 12。
- `cirrhosis.csv` 的 `Status` 表示死亡、删失或肝移植删失，不是“是否患肝硬化”。因此单病模型在默认设置下属于**肝硬化患者结局预测**。
- 原 `cirrhosis_processed(1).csv` 中四个症状列全为空，且 `HasCirrhosis` 与 `Status=D` 完全一致；该文件仅作为 legacy 审计材料保留。
- 三个独立疾病数据集没有共同患者 ID，不能直接推导真实共病。多标签脚本因此要求额外的患者级联合数据。
- 所有局限、目标定义与改动理由见 [`docs/METHODOLOGY_NOTES.md`](docs/METHODOLOGY_NOTES.md)、[`docs/DATA_QUALITY_REPORT.md`](docs/DATA_QUALITY_REPORT.md) 和 [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)。

## 赛题与论文

- 赛题原文：[`problem/APMCM2025_Problem_B.pdf`](problem/APMCM2025_Problem_B.pdf)
- 数据集说明：[`problem/dataset_description_appendix.docx`](problem/dataset_description_appendix.docx)
- 完整参赛论文：[`paper/Bapmcm25201637.pdf`](paper/Bapmcm25201637.pdf)

## License

代码以 [MIT License](LICENSE) 发布。论文与外部数据集仍分别受其原作者、赛事及数据源条款约束。
