# Data quality report

本报告由仓库中的竞赛 CSV 自动核对结果整理而成。

## Raw datasets

| Dataset | Rows | Columns | Missing values | Positive/outcome distribution |
|---|---:|---:|---:|---|
| Stroke | 5,110 | 12 | 201（均在 `bmi`） | `stroke=1`: 249；`stroke=0`: 4,861 |
| Heart disease | 918 | 12 | 0 | `HeartDisease=1`: 508；`0`: 410 |
| Cirrhosis cohort | 418 | 20 | 1,033 | `D`: 161；`C`: 232；`CL`: 25 |

三份原始表均未发现完全重复行。

## Important field checks

- Stroke `age` 范围为 0.08-82 岁；`bmi` 范围为 10.3-97.6。
- Heart `RestingBP` 和 `Cholesterol` 包含 0，应结合数据集定义决定其代表真实值、缺失占位符还是异常记录。
- Cirrhosis `Age` 的单位是天，范围为 9,598-28,650 天；模型保留原单位，标准化在训练管线内完成。
- Cirrhosis 原始结局为删失/死亡状态，若需要严谨的预后分析，应优先采用生存分析而不是把删失简单视为非死亡。

## Legacy processed files

### Heart and stroke

原处理版在完整数据集上完成独热编码和标准化。因为测试集的均值和标准差参与了缩放参数计算，这会造成轻微训练/测试信息泄漏。文件仍保存在 `data/processed/legacy/` 以便论文复核，但默认模型不读取它们。

### Cirrhosis

原 `cirrhosis_processed(1).csv` 存在两项关键问题：

1. `Ascites`、`Hepatomegaly`、`Spiders`、`Edema` 四列 418 行全部为空；
2. `HasCirrhosis` 与原始 `Status == "D"` 逐行完全一致（161 个正类），因此标签实质为死亡结局。

整理版将原 `Status` 映射为 `D -> 1`、`C/CL -> 0`，并明确将任务命名为“肝硬化队列死亡结局预测”。

## Corrected processed files

`src/01_preprocessing.py` 只执行：

- 统一缺失标记；
- 删除纯标识符列；
- 将中风 `bmi` 转为数值；
- 将肝硬化 `Status` 映射为二元死亡结局。

插补、独热编码、缩放和 SMOTE 均在模型训练时仅对训练集拟合。
