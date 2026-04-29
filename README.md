# Diabetes Medicine Recommender

## What This Project Does

This project:

1. Generates a synthetic diabetes patient dataset with 3,000 rows.
2. Creates guideline-inspired rule-based treatment labels.
3. Trains three scikit-learn models:
   - Logistic Regression
   - Random Forest Classifier
   - Gradient Boosting Classifier
4. Compares models using accuracy, weighted precision, weighted recall, and
   weighted F1-score.
5. Saves per-class precision, recall, F1-score, and support.
6. Saves a confusion matrix plot and feature importance outputs.
7. Saves the best model with `joblib`.
8. Provides a Streamlit app for interactive prediction.

## Folder Structure

```text
diabetes-medicine-recommender/
|-- generate_data.py
|-- train.py
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|-- models/
`-- results/
```

## Dataset Columns

The generated file is saved to `data/synthetic_diabetes_data.csv`.

Columns:

- `age`
- `bmi`
- `hba1c`
- `fasting_glucose`
- `systolic_bp`
- `diastolic_bp`
- `has_ckd`
- `has_cvd`
- `is_obese`
- `on_metformin`
- `treatment_label`

## Labeling Rules

The labels are created with these simplified rules:

- If `hba1c >= 11.5` or `systolic_bp >= 180`: Specialist referral
- Else if `hba1c >= 10` or `fasting_glucose >= 250`: Insulin consideration
- Else if `has_ckd == 1`: SGLT2 inhibitor
- Else if `has_cvd == 1`: SGLT2 inhibitor or GLP-1 RA
- Else if `bmi >= 30` and `hba1c >= 7.5`: GLP-1 receptor agonist
- Else if `hba1c >= 6.5`: Metformin
- Else: Lifestyle and monitoring

These rules are only for synthetic-data for educational purposes. 

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Generate the dataset:

```bash
python generate_data.py
```

Train and compare models:

```bash
python train.py
```

The script uses an 80/20 train/test split with stratification. 

Run the Streamlit app:

```bash
streamlit run app.py
```

## Outputs

After training, these files are created:

- `results/model_comparison.csv`
- `results/classification_report.csv`
- `results/confusion_matrix.png`
- `results/feature_importance.csv`
- `results/feature_importance.png`
- `results/test_predictions.csv`
- `results/run_metadata.json`
- `models/best_model.pkl`
- `models/scaler.pkl`
- `models/label_encoder.pkl`

## How To Interpret The Results

`results/model_comparison.csv` compares the three models on the held-out test
set. The script chooses the best model by weighted F1-score because this is a
multi-class problem with labels that are not perfectly balanced.

`results/classification_report.csv` gives class-by-class precision, recall,
F1-score, and support:

`results/confusion_matrix.png` shows where the best model confuses one treatment
class for another.

`results/feature_importance.csv` and `results/feature_importance.png` show which
input features the selected best model used most strongly.

`results/test_predictions.csv` stores each held-out test row with its true label
and predicted label. This is useful for error analysis.

`results/run_metadata.json` records the train/test split settings, features,
label classes, models trained, and selected best model.


## Clinical Safety Reminder
The model is not learning from real medical outcomes. It is learning to imitate
the rule-based labels created in `generate_data.py`. This project is done for learning a full machine learning workflow, but it does not make the recommendations clinically valid.

Real diabetes medication decisions depend on many factors that are not included
here, such as allergies, pregnancy status, kidney function lab values, medication
contraindications, side effects, cost, patient preference, and clinician judgment.
Do not use this project for real treatment decisions.
