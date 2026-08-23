# Metrics

- `paper_reported_metrics.csv`: 参赛论文中报告的历史数值；
- `reproduced_summary.csv`: 整理版在固定 80/20 分层留出集上的每病种最佳 ROC-AUC 结果；
- `model_comparison_*.csv`: 12 个候选模型的完整测试集指标；
- `spearman_results.csv`: Spearman 系数、原始 p 值、Bonferroni 校正 p 值与显著性；
- `smote_evaluation.csv`: 训练集内 SMOTE + Random Forest 检验；
- `smote_feature_importance.csv`: 对应的随机森林特征重要性。
- `run_environment.txt`: 本次复现实验的软件版本与拆分设置。

上述复现实验采用单次固定留出拆分，不代表外部临床验证。多标签指标文件只有在用户提供真正的患者级联合数据并运行脚本后才会生成。
