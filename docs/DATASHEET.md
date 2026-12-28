# Datasheet — Stroke Prediction Dataset (fedesoriano, Kaggle)

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for clinical risk prediction (cerebrovascular disease).
- **Source:** [https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).

## Composition
- **Instances:** 5,110 rows; each row is one patient.
- **Target:** `stroke` — 4.9% positive (Stroke).
- **Population:** adult and paediatric patients from an undisclosed source.
- **Missing data:** 0.4% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `gender` | Gender | categorical | 0.0% |
| `age` | Age | numeric | 0.0% |
| `hypertension` | Hypertension | numeric | 0.0% |
| `heart_disease` | Heart Disease | numeric | 0.0% |
| `ever_married` | Ever Married | categorical | 0.0% |
| `work_type` | Work Type | categorical | 0.0% |
| `Residence_type` | Residence Type | categorical | 0.0% |
| `avg_glucose_level` | Average Glucose Level (mg/dL) | numeric | 0.0% |
| `bmi` | Body Mass Index (BMI) | numeric | 3.9% |
| `smoking_status` | Smoking Status | categorical | 0.0% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- Severe class imbalance (~5% positives): even a good ROC AUC gives low positive predictive value.
- Provenance of the Kaggle dataset is undocumented, so external validity is unknown.
- Cross-sectional data: the model estimates association with prior stroke, not future stroke incidence.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@misc{fedesoriano2021stroke,
  author = {fedesoriano},
  title = {Stroke Prediction Dataset},
  howpublished = {Kaggle},
  year = {2021},
  url = {https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset}
}
```
