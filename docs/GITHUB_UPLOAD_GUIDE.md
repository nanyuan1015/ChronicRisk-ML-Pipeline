# GitHub upload checklist

## Before publishing

- [ ] 将 `README.md` 中的仓库克隆地址替换为你的 GitHub 用户名；
- [ ] 确认论文允许公开发布，必要时征得队友同意；
- [ ] 不上传包含个人隐私的医疗数据；
- [ ] 若上传 CSV，先核对数据集许可证和文件大小；
- [ ] 运行 `python scripts/verify_repository.py`；
- [ ] 在本地数据上重新运行实验后，再更新 README 中的“复现实验结果”。

## Create and push

```bash
git init
git add .
git commit -m "Initial commit: reproducible APMCM chronic disease prediction project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/APMCM2025-Chronic-Disease-Prediction.git
git push -u origin main
```

## Recommended repository settings

- Visibility: `Public`（仅在论文、代码与队友授权允许时）；
- Description: `Spearman analysis and machine-learning models for stroke, heart disease, and cirrhosis cohort risk | APMCM 2025`;
- Topics: `machine-learning`, `healthcare`, `mathematical-modeling`, `apmcm`, `multi-label-classification`, `disease-prediction`;
- Pin the repository on your profile after publication.

不要在 README 或简历中写未确认的奖项。若已获奖，可在取得证书或官方名单后补充。
