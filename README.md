# 🧠 Parkinson's Disease Prediction

[![CI](https://github.com/ibrahim-abd-elhadi/parkinsons-disease-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ibrahim-abd-elhadi/parkinsons-disease-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![XGBoost](https://img.shields.io/badge/model-XGBoost-orange)
![License](https://img.shields.io/badge/license-MIT-green)

A complete machine learning workflow that estimates Parkinson's disease risk from a patient's clinical profile. It covers EDA, leakage-safe model selection, hyperparameter tuning, threshold selection, SHAP explanations, an ablation study and an interactive Streamlit app.

| Hold-out ROC-AUC | PR-AUC | Accuracy | Recall | F1 |
|:---:|:---:|:---:|:---:|:---:|
| **0.974** | **0.971** | **95.0%** | **96.2%** | **0.960** |

<p align="center"><img src="reports/figures/evaluation.png" width="100%" alt="ROC, precision-recall and confusion matrix on the hold-out set"></p>

## Highlights

- **Leakage-safe protocol.** The 20% hold-out set is used exactly once. Model selection, tuning and the decision threshold all come from 5-fold stratified CV on the training split.
- **Four model families compared:** Logistic Regression, Random Forest, XGBoost and LightGBM. A tuned XGBoost model is shipped.
- **Explainable.** SHAP shows which features drive each prediction, both globally and per patient in the app.
- **Ablation study.** Without the clinician-administered scores (UPDRS, MoCA, functional assessment), ROC-AUC drops from 0.97 to 0.73. The model is therefore positioned as *diagnostic support*, not *early screening*.
- **Engineering:** importable `src/` package, reproducible training script, unit tests and GitHub Actions CI.

## Results

5-fold stratified cross-validation on the training split (1,684 patients):

| Model | ROC-AUC | PR-AUC | Accuracy | F1 | Recall |
|---|---|---|---|---|---|
| LightGBM | 0.967 ± 0.014 | 0.970 | 0.944 | 0.956 | 0.976 |
| XGBoost | 0.966 ± 0.015 | 0.972 | 0.943 | 0.955 | 0.970 |
| Random Forest | 0.958 ± 0.020 | 0.962 | 0.929 | 0.944 | 0.967 |
| Logistic Regression | 0.895 ± 0.020 | 0.932 | 0.812 | 0.851 | 0.864 |

The XGBoost model was tuned with 40 randomized-search iterations (best CV ROC-AUC 0.972). Its threshold of 0.55 is the F1-optimal cut-off on out-of-fold predictions. On the untouched hold-out set (421 patients) it reaches **ROC-AUC 0.974 and accuracy 95.0%**, with 11 false positives and 10 false negatives.

<p align="center">
  <img src="reports/figures/shap_summary.png" width="49%" alt="SHAP summary">
  <img src="reports/figures/assessment_scores.png" width="49%" alt="Assessment score distributions">
</p>

**What the model learned:** high UPDRS, more motor symptoms (tremor, rigidity, bradykinesia, postural instability), a low functional-assessment score and a low MoCA score all push the prediction towards Parkinson's. This matches the clinical meaning of each measure.

## Interactive app

```bash
streamlit run app/streamlit_app.py
```

Enter a patient profile to get the estimated probability, the decision against the tuned threshold, and a SHAP waterfall chart that explains that specific prediction.

## Quick start

```bash
git clone https://github.com/ibrahim-abd-elhadi/parkinsons-disease-prediction.git
cd parkinsons-disease-prediction
pip install -r requirements.txt

python src/parkinsons/train.py     # retrain: writes models/ and reports/figures/
pytest -q                          # run the tests
streamlit run app/streamlit_app.py # launch the demo
```

## Project structure

```
├── app/streamlit_app.py        # interactive predictor with per-patient SHAP explanation
├── data/                       # raw dataset (2,105 patients × 35 columns)
├── models/
│   ├── model.joblib            # tuned XGBoost + feature list + decision threshold
│   └── metrics.json            # CV comparison, best params, hold-out metrics
├── notebooks/
│   ├── 01_eda.ipynb            # data quality, distributions, symptom prevalence, correlations
│   └── 02_modeling.ipynb       # comparison, tuning, threshold, evaluation, SHAP, ablation
├── reports/figures/            # figures used in this README
├── src/parkinsons/
│   ├── data.py                 # loading, validation, feature groups, feature engineering
│   └── train.py                # end-to-end training pipeline
└── tests/                      # data and model tests (pytest)
```

## Methodology

1. **Data quality:** no missing values or duplicates. `PatientID` and the constant `DoctorInCharge` column are dropped.
2. **Feature engineering:** `HighBP` (≥140/90), `HighCholesterol` (>200), `MotorSymptomCount` and `NonMotorSymptomCount`. The raw age and BMI values are kept, because binning them discards information that tree models can use.
3. **Model selection:** four model families compared on ROC-AUC, PR-AUC, accuracy, F1 and recall with 5-fold stratified CV.
4. **Tuning:** randomized search over XGBoost depth, learning rate, subsampling and regularization.
5. **Threshold:** chosen on out-of-fold training predictions to maximize F1. The test set is never used for any decision.
6. **Evaluation:** one pass over the 20% hold-out set, followed by SHAP analysis and the ablation study.

## Limitations

- **The data is synthetic** ([Kaggle, Rabie El Kharoua](https://www.kaggle.com/datasets/rabieelkharoua/parkinsons-disease-dataset-analysis)). Step-shaped score patterns like the ones here would not appear in real cohorts, so real-world performance would be lower.
- Most of the signal comes from assessments that clinicians run once they already suspect the disease.
- **Not a medical device.** This project is for education and portfolio purposes only.

## Author

**Ibrahim Abd-Elhady** · [GitHub](https://github.com/ibrahim-abd-elhadi) · [LinkedIn](https://www.linkedin.com/in/ibrahim-abd-elhady)
