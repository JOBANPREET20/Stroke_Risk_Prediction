# 🧠 Stroke Risk Prediction

Predict the risk of stroke from demographic, health and lifestyle information. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Prediction with probability score
- Insights page: model metrics, feature importance, target distribution, correlation heatmap and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
Stroke_Risk_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── stroke_data.csv     # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/Stroke_Risk_Prediction.git
   cd Stroke_Risk_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- Gender
- Age
- Hypertension
- Heart Disease
- Ever Married
- Work Type
- Residence Type
- Average Glucose Level (mg/dL)
- Body Mass Index (BMI)
- Smoking Status

## Model

- **Task:** Binary classification of `stroke`
- **Algorithm:** Logistic Regression (class-balanced, for an imbalanced dataset)
- **Train/test split:** 80/20 (4088 / 1022 rows)
- **Most important features:** Age, Work Type, Average Glucose Level (mg/dL), Smoking Status, Heart Disease

| Metric | Test score |
|---|---|
| Accuracy | 0.7456 |
| Precision | 0.1379 |
| Recall | 0.8000 |
| F1 Score | 0.2353 |
| ROC AUC | 0.8437 |

## Dataset

[Stroke Prediction Dataset (fedesoriano, Kaggle)](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — 5,110 rows, 12 columns.

## Disclaimer

This project is for educational purposes only and must not be used as medical advice.

## Acknowledgements

- Dataset: Stroke Prediction Dataset (fedesoriano, Kaggle)
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
