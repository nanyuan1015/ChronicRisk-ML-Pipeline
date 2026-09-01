# ChronicRisk ML Pipeline

> 面向中风、心脏病与肝硬化队列结局的可复现统计分析与机器学习工程项目

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Repository checks](https://github.com/nanyuan1015/APMCM2025-Chronic-Disease-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/nanyuan1015/APMCM2025-Chronic-Disease-Prediction/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Research Code](https://img.shields.io/badge/use-research%20only-brown)](docs/MODEL_CARD.md)

本项目构建了一套从原始医疗表格数据到可审计实验结果的机器学习流水线，覆盖数据质量检查、预处理、Spearman 秩相关分析、类别不平衡处理、12 种分类模型统一评测、结果可视化与仓库自动校验。

项目使用三个相互独立的公开队列分别完成中风风险预测、心脏病风险预测和肝硬化患者结局预测。由于三个数据集之间不存在共同患者标识，项目不会将其按行拼接，也不会把独立样本错误解释为真实共病关系。

> [!IMPORTANT]
> 本仓库是软件工程与机器学习研究项目，不构成医疗诊断、治疗建议或临床部署工具。仓库中的模型结果均为公开数据上的回顾性实验结果。

## 项目概览

| 项目维度 | 内容 |
|---|---|
| 项目类型 | 数据科学 / 机器学习工程 / 可复现研究 |
| 主要任务 | 中风二分类、心脏病二分类、肝硬化患者结局预测 |
| 核心技术 | Pandas、SciPy、scikit-learn、imbalanced-learn、Matplotlib、Seaborn |
| 工程重点 | 防止数据泄漏、统一评测、结果落盘、数据边界检查、CI 自动验证 |
| 当前状态 | 可复现实验流程已完成，持续整理为作品集项目 |

## 我解决了什么问题

许多表格型机器学习实验能够在单个 Notebook 中得到结果，但往往存在预处理口径不一致、测试集信息泄漏、结果难以复现以及不同数据集被错误拼接等问题。本项目将原始分析过程整理为可以逐步运行和审计的工程流程：

- **统一预处理**：缺失值处理、编码、缩放和采样全部在训练集内拟合，测试集保持独立；
- **稳健统计分析**：使用 Spearman 秩相关和 Bonferroni 多重校正，适配偏态、重尾及含异常值的医疗数据；
- **统一模型基准**：在相同拆分和评价口径下比较 12 种分类器；
- **不平衡学习评估**：单独检验 SMOTE 对灵敏度、特异度和整体性能的影响；
- **明确数据契约**：患者级多标签流程只接受同一患者同时具有三项标签的数据；
- **可复现输出**：图表、模型指标、数据质量记录和运行环境信息保存到固定目录；
- **自动仓库检查**：GitHub Actions 检查关键文件、Python 语法、CSV 标签字段、本地链接和遗留硬编码路径。

## 系统流程

```mermaid
flowchart LR
    A[原始 CSV] --> B[数据质量检查]
    B --> C[训练集内预处理]
    C --> D[Spearman 统计分析]
    C --> E[12 模型统一训练]
    E --> F[SMOTE 敏感性实验]
    D --> G[聚合指标与图表]
    F --> G
    G --> H[结果审计与仓库校验]
```

默认流程分别处理三个独立队列。只有用户提供满足患者级数据契约的联合标签表时，才会启用可选的多标签建模模块。

## 可复现实验结果

下表由仓库内原始 CSV 重新运行生成。所有模型使用固定随机种子、80/20 分层拆分及训练集内预处理。数值为一次锁定留出测试结果，不是交叉验证均值，也不是临床外部验证。

| 任务 | 本次最优 ROC-AUC 模型 | ROC-AUC | Accuracy | Balanced Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| 中风 | Logistic Regression | 0.844 | 0.746 | 0.771 | 0.800 | 0.743 |
| 心脏病 | KNN | 0.950 | 0.913 | 0.911 | 0.931 | 0.890 |
| 肝硬化患者结局 | Logistic Regression | 0.931 | 0.881 | 0.874 | 0.844 | 0.904 |

完整逐模型结果位于 `results/metrics/model_comparison_*.csv`，SMOTE 结果位于 [`results/metrics/smote_evaluation.csv`](results/metrics/smote_evaluation.csv)。原竞赛论文报告值保留在 [`results/metrics/paper_reported_metrics.csv`](results/metrics/paper_reported_metrics.csv)，仅用于审计和版本对照，不与重现实验混用。

## 结果展示

### 端到端研究流程

![Research workflow](results/figures/paper_workflow.jpg)

### 中风模型 ROC 对比

![Stroke ROC comparison](results/figures/stroke_roc_comparison.png)

### 心脏病模型 ROC 对比

![Heart disease ROC comparison](results/figures/heart_roc_comparison.png)

### 肝硬化患者结局 ROC 对比

![Cirrhosis cohort ROC comparison](results/figures/cirrhosis_roc_comparison.png)

## 工程实现

| 模块 | 实现内容 | 对应文件 |
|---|---|---|
| 数据预处理 | 字段清洗、缺失值处理、编码及默认处理数据生成 | `src/01_preprocessing.py` |
| 探索性分析 | 三个任务的数据分布与可视化 | `src/02_eda_*.py` |
| 统计检验 | Spearman 秩相关与 Bonferroni 校正 | `src/02_spearman_analysis.py` |
| 模型基准 | 三项任务的统一多模型比较 | `src/03_model_comparison_*.py` |
| 不平衡实验 | SMOTE 前后模型性能和特征重要性比较 | `src/04_model_evaluation_smote.py` |
| 多标签接口 | 严格患者级输入校验及可选联合建模 | `src/05_multilabel_prediction.py` |
| 结果可视化 | 多标签实验结果图形生成 | `src/06_multilabel_visualization.py` |
| 仓库质量门禁 | 目录、语法、数据字段、链接和路径检查 | `scripts/verify_repository.py` |

## 快速开始

### 1. 创建运行环境

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 验证仓库完整性

```bash
python scripts/verify_repository.py
```

### 3. 生成默认处理数据

```bash
python src/01_preprocessing.py
```

原始数据位于：

```text
data/raw/stroke.csv
data/raw/heart.csv
data/raw/cirrhosis.csv
```

用户提供的历史处理版保存在 `data/processed/legacy/`，仅用于审计，不作为默认输入。

### 4. 运行统计分析与单任务模型

```bash
python src/02_spearman_analysis.py

python src/03_model_comparison_stroke.py
python src/03_model_comparison_heart.py
python src/03_model_comparison_cirrhosis.py

python src/04_model_evaluation_smote.py
```

### 5. 运行可选患者级多标签流程

多标签输入必须保证每一行对应同一名患者，并至少包含 `HeartDisease`、`Stroke` 和 `Cirrhosis` 三个二元标签。可以从以下模板开始：

```text
data/processed/comorbidity_patient_level.template.csv
```

准备 `data/processed/comorbidity_patient_level.csv` 后运行：

```bash
python src/05_multilabel_prediction.py
python src/06_multilabel_visualization.py
```

## 项目结构

```text
APMCM2025-Chronic-Disease-Prediction/
├── .github/workflows/ci.yml       # 自动仓库校验
├── data/
│   ├── raw/                       # 三个独立公开队列
│   └── processed/                 # 默认处理版与 legacy 审计材料
├── docs/                          # 方法、数据质量、来源映射和模型卡
├── paper/                         # 原始竞赛论文归档
├── problem/                       # 原始题目与数据说明归档
├── results/
│   ├── figures/                   # 可视化结果
│   └── metrics/                   # 聚合评价指标
├── scripts/
│   └── verify_repository.py       # 轻量质量门禁
├── src/                           # 可分步运行的分析与建模模块
├── LICENSE
├── README.md
└── requirements.txt
```

## 数据与方法边界

- 中风和心脏病数据用于对应的二分类任务；
- `cirrhosis.csv` 全部样本均来自肝硬化患者，`Status` 表示死亡、删失或肝移植删失，因此该任务属于患者结局预测，不是“是否患肝硬化”预测；
- 三个数据集没有共同患者 ID，不能直接估计真实患者级共病关系；
- SMOTE 只在训练数据上执行，不接触留出测试集；
- 当前数值来自单次分层留出评估，不能替代多中心外部验证；
- 模型输出仅用于教学、研究和工程验证。

详细说明：

- [数据质量报告](docs/DATA_QUALITY_REPORT.md)
- [方法学说明](docs/METHODOLOGY_NOTES.md)
- [模型卡与适用边界](docs/MODEL_CARD.md)
- [数据与代码来源映射](docs/SOURCE_MAPPING.md)

## 项目沿革

本项目起源于 **2025 第十五届亚太地区大学生数学建模竞赛（APMCM）B题**，原参赛成果获得一等奖，参赛编号为 `apmcm25201637`。

赛后版本不再只是比赛论文附件，而是对原始代码和实验进行持续工程化整理：修复硬编码路径、统一训练与测试边界、补全第12个候选模型、重建可复现实验结果、增加数据契约和自动仓库检查，并明确原始共病分析不能由三个独立数据集直接支持。

- [原始赛题](problem/APMCM2025_Problem_B.pdf)
- [数据集说明](problem/dataset_description_appendix.docx)
- [原始参赛论文](paper/Bapmcm25201637.pdf)
- [论文报告结果审计表](results/metrics/paper_reported_metrics.csv)

## Roadmap

- [x] 重构数据处理和单任务模型流程
- [x] 统一模型评价口径并保存聚合结果
- [x] 增加数据质量、模型卡和来源说明
- [x] 增加仓库自动校验与GitHub Actions
- [ ] 将运行参数进一步迁移到统一配置文件
- [ ] 增加核心预处理函数的单元测试
- [ ] 提供轻量命令行入口或交互式结果演示

## License

代码以 [MIT License](LICENSE) 发布。论文、赛题和外部数据集仍分别受赛事及其原始来源条款约束。
