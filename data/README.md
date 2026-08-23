# Data preparation

本仓库已包含竞赛附件中的三份原始 CSV。下列公开页面用于核对字段含义、数据出处与使用条款。

详细归属与许可证记录见 [`LICENSES.md`](LICENSES.md)。

| 文件名 | 推荐公开来源 | 关键目标列 | 备注 |
|---|---|---|---|
| `stroke.csv` | [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) | `stroke` | 原文件通常名为 `healthcare-dataset-stroke-data.csv` |
| `heart.csv` | [Kaggle Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) | `HeartDisease` | 918 行、11 个预测特征 |
| `cirrhosis.csv` | [UCI Cirrhosis Patient Survival Prediction](https://archive.ics.uci.edu/dataset/878/cirrhosis+patient+survival+prediction+dataset-1) | `Status` | 目标是患者结局，不是肝硬化诊断 |

## Expected raw schema

### Stroke

至少需要：

```text
gender, age, hypertension, heart_disease, ever_married, work_type,
Residence_type, avg_glucose_level, bmi, smoking_status, stroke
```

`id` 可选，预处理时会删除。

### Heart disease

至少需要：

```text
Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS,
RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope, HeartDisease
```

### Cirrhosis cohort

至少需要：

```text
N_Days, Status, Drug, Age, Sex, Ascites, Hepatomegaly, Spiders,
Edema, Bilirubin, Cholesterol, Albumin, Copper, Alk_Phos, SGOT,
Tryglicerides, Platelets, Prothrombin, Stage
```

UCI 页面可能使用 `Tryglicerides`（原始拼写）。代码不会依赖该列名的特定拼写。

## Patient-level multilabel data

真实共病模型必须使用同一患者的联合记录，不能把三个不同数据集按行拼接。请复制模板并补充数据：

```text
data/processed/comorbidity_patient_level.template.csv
  -> data/processed/comorbidity_patient_level.csv
```

要求：

- 每一行对应同一名患者或同一次合法关联后的就诊记录；
- 必须包含 `HeartDisease`、`Stroke`、`Cirrhosis` 三个 `0/1` 标签；
- 其余列作为共享预测特征；
- 不要上传姓名、证件号、地址等可识别个人信息。

## Outputs

运行 `python src/01_preprocessing.py` 后生成：

```text
data/processed/stroke_processed.csv
data/processed/heart_processed.csv
data/processed/cirrhosis_processed.csv
```

这些文件保留分类变量，插补、编码与缩放在训练管线中拟合，避免测试集信息泄漏。

## Included legacy processed files

用户提供的原处理版保存在 `data/processed/legacy/`，仅用于审计和与论文附录对照：

| 文件 | 说明 |
|---|---|
| `heart_processed_global_scaled.csv` | 完整数据集独热编码并全局标准化 |
| `stroke_processed_global_scaled.csv` | 完整数据集填补、独热编码并全局标准化 |
| `cirrhosis_processed_original.csv` | 含 `HasCirrhosis` 标签的原处理版 |

默认建模脚本不会读取这些 legacy 文件。已确认原肝硬化处理版中 `Ascites`、`Hepatomegaly`、`Spiders`、`Edema` 四列全部为空，且 `HasCirrhosis` 与原始数据的 `Status == "D"` 完全一致，因此它表示死亡结局而不是肝硬化诊断。
