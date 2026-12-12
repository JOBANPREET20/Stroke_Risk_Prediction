# 🧠 Stroke Risk Prediction: a reproducible machine-learning study

[![CI](https://github.com/JOBANPREET20/Stroke_Risk_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JOBANPREET20/Stroke_Risk_Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

> **Abstract.** Predict the risk of stroke from demographic, health and lifestyle information. We study binary classification of **Stroke** vs **No stroke** (prevalence 4.9%) on the public *Stroke Prediction Dataset (fedesoriano, Kaggle)* dataset
> (n = 5,110, 10 features). 7 model families — from a dummy baseline and
> logistic regression to gradient-boosted trees (XGBoost, LightGBM, CatBoost)
> and a stacking ensemble — were tuned with Bayesian optimisation (Optuna TPE) and compared with
> 5-fold x 1 repeats cross-validation. The best model by mean CV ROC AUC, **LightGBM**, achieved a held-out
> ROC AUC of **0.841 (95% CI 0.783–0.896)**, PR AUC 0.261 (95% CI 0.166–0.377), sensitivity 0.820 and specificity 0.725 at a decision threshold of 0.05. All results are reported with 95% bootstrap confidence intervals, and predictions are explained
> with SHAP. The most influential features were Age, Average Glucose Level (mg/dL), Body Mass Index (BMI), Hypertension and Smoking Status.

<p align="center"><img src="reports/figures/cv_model_comparison.png" width="80%"></p>

## Contents

1. [Introduction](#1-introduction)
2. [Data](#2-data)
3. [Methods](#3-methods)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [Limitations and ethical considerations](#6-limitations-and-ethical-considerations)
7. [Reproducing this study](#7-reproducing-this-study)
8. [Interactive app](#8-interactive-app)
9. [Citation](#9-citation)
10. [References](#10-references)

## 1. Introduction

Machine-learning models in clinical risk prediction (cerebrovascular disease) are often reported with a single accuracy number from a single
train/test split, which hides variance, miscalibration and the gap to simple baselines. This repository applies a
more rigorous protocol, following the TRIPOD reporting guideline (Collins et al., 2015) where applicable:

- every model is compared against a **dummy baseline** and a **linear model**;
- hyper-parameters are tuned **inside** the training data only; the test set is used **once**;
- performance is reported as **mean ± SD over repeated cross-validation** and with **bootstrap confidence intervals**;
- differences between models are tested with the **corrected resampled t-test** (Nadeau & Bengio, 2003);
- the deployed model is **calibrated**, has a principled decision threshold and is **explained with SHAP**;
- a [model card](docs/MODEL_CARD.md) and a [datasheet](docs/DATASHEET.md) document intended use and data provenance.

## 2. Data

| Property | Value |
|---|---|
| Source | [Stroke Prediction Dataset (fedesoriano, Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |
| Population | adult and paediatric patients from an undisclosed source |
| Rows / features | 5,110 / 10 (5 numeric, 5 categorical) |
| Target | `stroke` — binary classification of **Stroke** vs **No stroke** (prevalence 4.9%) |
| Missing values | 0.4% of feature cells (imputed inside the CV pipeline) |
| Split | stratified 80% train (n = 4,088) / 20% test (n = 1,022), seed 42 |

![target distribution](reports/figures/target_distribution.png)

See [`docs/DATASHEET.md`](docs/DATASHEET.md) for collection details and known biases.

## 3. Methods

**Pre-processing.** Median imputation and standardisation for numeric features; most-frequent imputation and
one-hot encoding for categorical features. All steps are fitted inside each CV fold (scikit-learn `Pipeline`) to
avoid information leakage.

**Models.** Dummy baseline, Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, Stacking Ensemble. The stacking ensemble combines the tuned base learners with a
logistic-regression meta-learner trained on out-of-fold predictions.

**Hyper-parameter optimisation.** Optuna TPE sampler (Akiba et al., 2019), 15 trials per model,
3-fold CV on the training set, objective = ROC AUC.

**Model selection.** 5-fold x 1 repeats stratified cross-validation on the training set; the model with
the best mean ROC AUC is selected and refitted on the full training set.

**Evaluation.**
- Held-out test metrics with 95% percentile bootstrap confidence intervals (1,000 resamples).
- Corrected resampled t-test comparing the selected model with every other model on CV ROC AUC.
- **Calibration.** The selected model's out-of-fold training probabilities are recalibrated with Platt scaling (logistic recalibration), and calibration is reported with the Brier score, expected calibration error (ECE) and reliability diagrams.
- **Decision threshold.** Chosen on out-of-fold training predictions by Youden’s J statistic, never on the test set.
- **Class imbalance.** Class-weighted losses (`class_weight='balanced'` / `scale_pos_weight`) during training; PR AUC and balanced accuracy are reported alongside ROC AUC.
- **Clinical utility.** Decision-curve analysis (net benefit vs. threshold probability; Vickers & Elkin, 2006).
- **Caveats.** Hyper-parameters were tuned on the same training data used for repeated CV, so CV scores are
  mildly optimistic and are used only to rank models; the held-out test set gives the unbiased estimate.
  Percentile bootstrap intervals collapse to a single value when a rate is 0% or 100% on the test set
  (e.g. no false positives); such intervals understate uncertainty. The t-test p-values compare the CV winner on
  the same folds that selected it and are not adjusted for selection or multiple comparisons, so treat them as
  descriptive.

**Explainability.** Model-agnostic SHAP values (Lundberg & Lee, 2017) computed in the original feature space for the
complete deployed pipeline, using a background sample of 50 training rows.

All settings live in [`config.yaml`](config.yaml); the full pipeline is in [`src/train.py`](src/train.py).

## 4. Results

Selected model: **LightGBM** (highest mean CV ROC AUC).

### Cross-validation (5-fold x 1 repeats, training set, n=4088)

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.850 ± 0.014 | 0.218 ± 0.050 | 0.128 ± 0.008 | 0.775 ± 0.020 | 0.754 ± 0.040 | 0.796 ± 0.013 | 0.263 ± 0.015 | 0.36 |
| Stacking Ensemble | 0.848 ± 0.012 | 0.205 ± 0.054 | 0.042 ± 0.001 | 0.500 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 15.79 |
| Random Forest | 0.847 ± 0.013 | 0.201 ± 0.046 | 0.097 ± 0.007 | 0.729 ± 0.037 | 0.603 ± 0.077 | 0.856 ± 0.017 | 0.273 ± 0.031 | 1.10 |
| XGBoost | 0.846 ± 0.017 | 0.206 ± 0.052 | 0.163 ± 0.007 | 0.781 ± 0.017 | 0.869 ± 0.032 | 0.693 ± 0.012 | 0.221 ± 0.010 | 0.16 |
| CatBoost | 0.840 ± 0.011 | 0.196 ± 0.037 | 0.166 ± 0.008 | 0.772 ± 0.019 | 0.854 ± 0.036 | 0.690 ± 0.019 | 0.216 ± 0.011 | 0.16 |
| Logistic Regression | 0.840 ± 0.013 | 0.190 ± 0.048 | 0.172 ± 0.008 | 0.770 ± 0.024 | 0.809 ± 0.039 | 0.732 ± 0.019 | 0.230 ± 0.019 | 0.06 |
| Dummy baseline | 0.500 ± 0.000 | 0.049 ± 0.001 | 0.046 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.03 |

### Held-out test set (n=1022), 95% bootstrap CI

| Model | ROC AUC | PR AUC | Brier score | Balanced accuracy | Sensitivity (recall) | Specificity | F1 score |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.841 (0.783–0.896) | 0.261 (0.166–0.377) | 0.125 (0.114–0.136) | 0.793 (0.734–0.850) | 0.780 (0.667–0.894) | 0.807 (0.781–0.832) | 0.282 (0.211–0.348) |
| Stacking Ensemble | 0.849 (0.791–0.899) | 0.276 (0.180–0.393) | 0.041 (0.031–0.051) | 0.500 (0.500–0.500) | 0.000 (0.000–0.000) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) |
| Random Forest | 0.837 (0.779–0.892) | 0.262 (0.169–0.382) | 0.091 (0.082–0.101) | 0.782 (0.717–0.846) | 0.680 (0.556–0.804) | 0.884 (0.863–0.903) | 0.345 (0.256–0.425) |
| XGBoost | 0.850 (0.795–0.899) | 0.276 (0.180–0.398) | 0.162 (0.149–0.176) | 0.761 (0.704–0.815) | 0.820 (0.714–0.922) | 0.703 (0.675–0.731) | 0.216 (0.161–0.266) |
| CatBoost | 0.844 (0.789–0.895) | 0.284 (0.184–0.394) | 0.163 (0.150–0.176) | 0.752 (0.689–0.808) | 0.800 (0.686–0.911) | 0.704 (0.677–0.732) | 0.212 (0.155–0.263) |
| Logistic Regression | 0.841 (0.782–0.894) | 0.258 (0.171–0.372) | 0.167 (0.154–0.180) | 0.769 (0.710–0.826) | 0.800 (0.686–0.911) | 0.739 (0.713–0.767) | 0.233 (0.173–0.291) |
| Dummy baseline | 0.500 (0.500–0.500) | 0.049 (0.036–0.062) | 0.047 (0.035–0.058) | 0.500 (0.500–0.500) | 0.000 (0.000–0.000) | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) |
| **Final: calibrated LightGBM @ threshold 0.049** | 0.841 (0.783–0.896) | 0.261 (0.166–0.377) | 0.041 (0.031–0.051) | 0.773 (0.716–0.825) | 0.820 (0.714–0.922) | 0.725 (0.699–0.752) | 0.229 (0.171–0.282) |

### Statistical comparison (corrected resampled t-test on CV ROC AUC)

| Comparison | t | p-value |
|---|---|---|
| LightGBM vs Dummy baseline | 38.51 | <0.0001 |
| LightGBM vs Logistic Regression | 1.29 | 0.2667 |
| LightGBM vs Random Forest | 1.08 | 0.3423 |
| LightGBM vs XGBoost | 0.73 | 0.5077 |
| LightGBM vs CatBoost | 2.01 | 0.1152 |
| LightGBM vs Stacking Ensemble | 0.37 | 0.7301 |


| | |
|---|---|
| ![roc curves](reports/figures/roc_curves.png) | ![pr curves](reports/figures/pr_curves.png) |
| ![calibration](reports/figures/calibration.png) | ![confusion matrix](reports/figures/confusion_matrix.png) |
| ![decision curve](reports/figures/decision_curve.png) |  |

Machine-readable results: [`reports/metrics.json`](reports/metrics.json), [`reports/cv_results.csv`](reports/cv_results.csv),
[`reports/test_metrics.csv`](reports/test_metrics.csv), [`reports/best_params.json`](reports/best_params.json).

## 5. Explainability

| Global importance (mean \|SHAP\|) | SHAP summary (beeswarm) |
|---|---|
| ![SHAP importance](reports/figures/shap_importance.png) | ![SHAP summary](reports/figures/shap_summary.png) |

The five most important features were **Age**, **Average Glucose Level (mg/dL)**, **Body Mass Index (BMI)**, **Hypertension**, **Smoking Status**. SHAP values describe the model's behaviour, not
causal effects. The app shows a per-prediction SHAP waterfall for every input.

## 6. Limitations and ethical considerations

- Severe class imbalance (~5% positives): even a good ROC AUC gives low positive predictive value.
- Provenance of the Kaggle dataset is undocumented, so external validity is unknown.
- Cross-sectional data: the model estimates association with prior stroke, not future stroke incidence.
- Results come from a single public dataset with internal validation only; **external validation** on an independent cohort has not been performed.
- This is a research and educational project. It is **not a medical device** and must not be used for diagnosis or treatment decisions.

## 7. Reproducing this study

```bash
git clone https://github.com/JOBANPREET20/Stroke_Risk_Prediction.git && cd Stroke_Risk_Prediction
python -m venv .venv && source .venv/bin/activate
make install     # pip install -r requirements.txt
make train       # full study: tuning, repeated CV, bootstrap CIs, SHAP (~5 min on 2 CPUs)
make test        # unit, data, model and app tests (pytest)
make app         # streamlit run app.py
```

`python -m src.train --fast --output-dir /tmp/run` runs a quick smoke version (used in CI). Results are
deterministic for a fixed `seed` in `config.yaml`. The study was run with Python 3.10.12,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM
4.7.0, CatBoost 1.2.10, Optuna 5.1.0 and
SHAP 0.49.1.

```
Stroke_Risk_Prediction/
├── app.py                 # Streamlit app (prediction + SHAP, model comparison, dataset, model card)
├── config.yaml            # experiment configuration (features, models, tuning, evaluation)
├── dataset/               # raw public dataset
├── src/
│   ├── data.py            # loading, target mapping, stratified split
│   ├── features.py        # leakage-safe preprocessing pipeline
│   ├── models.py          # model zoo, search spaces, stacking, Platt calibration
│   ├── tuning.py          # Optuna hyper-parameter search
│   ├── evaluation.py      # metrics, repeated CV, bootstrap CIs, corrected t-test, decision curves
│   ├── explain.py         # SHAP in the raw feature space
│   ├── plots.py           # publication-style figures
│   ├── predict.py         # inference API
│   └── train.py           # end-to-end experiment
├── reports/               # generated tables, metrics and figures
├── saved_models/          # final model bundle (joblib)
├── docs/                  # model card, datasheet, references
├── tests/                 # pytest suite
└── .github/workflows/     # continuous integration
```

## 8. Interactive app

`streamlit run app.py` opens an app with five pages: **Prediction** (with a calibrated
probability and a per-prediction SHAP explanation), **Model Comparison**, **Explainability**,
**Dataset** and **Model Card**.

## 9. Citation

If you use this code, please cite it (see also [`CITATION.cff`](CITATION.cff)) and the original dataset:

```bibtex
@software{gill2026stroke,
  author = {Gill, Jobanpreet},
  title = {Stroke Risk Prediction: a reproducible machine-learning study},
  year = {2026},
  url = {https://github.com/JOBANPREET20/Stroke_Risk_Prediction},
  license = {Apache-2.0}
}

@misc{fedesoriano2021stroke,
  author = {fedesoriano},
  title = {Stroke Prediction Dataset},
  howpublished = {Kaggle},
  year = {2021},
  url = {https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset}
}
```

## 10. References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
- Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ*, 350, g7594.
- Gebru, T., et al. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12).
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\**.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3).
- Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*.
- Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis. *Medical Decision Making*, 26(6).
- Dataset: see [`docs/references.bib`](docs/references.bib).

## License

Code is released under the [Apache 2.0 License](LICENSE). The dataset is redistributed under its original terms; see the source link above.
