# Source file mapping

| 原附件 | 整理后位置 | 处理结果 |
|---|---|---|
| `预处理.txt` | `src/01_preprocessing.py` | 改为相对路径；移除全数据标准化；增加列校验和命令行参数 |
| `stroke.txt` | `src/02_eda_stroke.py` | 统一输出目录；关闭图形句柄；相关分析改为 Spearman |
| `heart.txt` | `src/02_eda_heart.py` | 删除重复导入；改进雷达图归一化；统一输出目录 |
| `cir.txt` | `src/02_eda_cirrhosis.py` | 明确 `Status` 为结局；保留缺失值并进行稳健处理 |
| 论文附录 Spearman 代码 | `src/02_spearman_analysis.py` | 实现三病统一分析与 Bonferroni 校正 |
| `问题二s.txt` | `src/03_model_comparison_stroke.py` | 抽取公共训练逻辑；固定随机种子；输出完整指标 |
| `问题二h.txt` | `src/03_model_comparison_heart.py` | 同上 |
| `问题二c.txt` | `src/03_model_comparison_cirrhosis.py` | 同上，并明确任务为肝硬化队列结局预测 |
| `问题二检验.txt` | `src/04_model_evaluation_smote.py` | SMOTE 仅作用于训练集；输出敏感度、特异度和 AUC |
| `问题三.txt` | `src/05_multilabel_prediction.py` | 禁止无 ID 的跨数据集行拼接；要求患者级联合表 |
| `问题三可视化(1).txt` | `src/06_multilabel_visualization.py` | 采用优化版思路；从患者级真实标签和模型输出生成图表 |
| `问题三可视化.txt` | - | 被优化版替代，不重复保留 |
| `患病预测.txt` | - | 文件可读，但原流程以聚类标签训练分类器并使用独立概率乘积；未纳入主线代码 |
| `Bapmcm25201637.pdf` | `paper/Bapmcm25201637.pdf` | 原样保留 |
| `B题 疾病的预测与大数据分析.pdf` | `problem/APMCM2025_Problem_B.pdf` | 赛题原文，原样保留 |
| `附录：数据集说明.docx` | `problem/dataset_description_appendix.docx` | 数据字段说明，原样保留 |
| 三份原始 CSV | `data/raw/` | 原样保留 |
| 三份处理后 CSV | `data/processed/legacy/` | 重命名归档，避免覆盖修正版 |

## Why `患病预测.txt` was retired

该脚本并非损坏文件。它使用 K-Means 由输入特征产生“高/低风险组”，随后再用同一组输入特征训练随机森林预测该风险组，评估结果容易反映对聚类边界的复现，而不是独立的疾病风险验证。其共病概率还依赖疾病条件独立假设。为避免在作品集中暴露循环目标与未经验证的联合概率，整理版不把它放入可运行主线。
