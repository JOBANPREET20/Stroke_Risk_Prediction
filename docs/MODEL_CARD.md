# Model Card — Stroke Risk Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated LightGBM, selected from 7 candidates by 5-fold x 1 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (15 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of Stroke and a binary decision at threshold 0.049.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in clinical risk prediction (cerebrovascular disease).
- **Out of scope:** clinical diagnosis, triage or treatment decisions; use on populations unlike the training data.

## Factors
- Training population: adult and paediatric patients from an undisclosed source.
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
ROC AUC (discrimination), PR AUC (positive-class focus), Brier score and ECE (calibration), sensitivity, specificity, PPV, NPV, F1 and MCC at the chosen threshold. Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Stroke Prediction Dataset (fedesoriano, Kaggle) — n = 5,110; 4,088 training / 1,022 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.841 (95% CI 0.783–0.896) |
| PR AUC | 0.261 (95% CI 0.166–0.377) |
| Brier score | 0.041 (95% CI 0.031–0.051) |
| ECE | 0.008 (95% CI 0.004–0.022) |
| Accuracy | 0.730 (95% CI 0.705–0.755) |
| Balanced accuracy | 0.773 (95% CI 0.716–0.825) |
| Sensitivity | 0.820 (95% CI 0.714–0.922) |
| Specificity | 0.725 (95% CI 0.699–0.752) |
| PPV (precision) | 0.133 (95% CI 0.096–0.168) |
| NPV | 0.987 (95% CI 0.979–0.995) |
| F1 | 0.229 (95% CI 0.171–0.282) |
| MCC | 0.256 (95% CI 0.196–0.313) |

## Ethical considerations
- Severe class imbalance (~5% positives): even a good ROC AUC gives low positive predictive value.
- Provenance of the Kaggle dataset is undocumented, so external validity is unknown.
- Cross-sectional data: the model estimates association with prior stroke, not future stroke incidence.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
