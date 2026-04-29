from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("data")
OUTPUT_PATH = DATA_DIR / "synthetic_diabetes_data.csv"
RANDOM_SEED = 42
N_ROWS = 3000


def choose_treatment(row):
    if row["hba1c"] >= 11.5 or row["systolic_bp"] >= 180:
        return "Specialist referral"
    if row["hba1c"] >= 10 or row["fasting_glucose"] >= 250:
        return "Insulin consideration"
    if row["has_ckd"] == 1:
        return "SGLT2 inhibitor"
    if row["has_cvd"] == 1:
        return "SGLT2 inhibitor or GLP-1 RA"
    if row["bmi"] >= 30 and row["hba1c"] >= 7.5:
        return "GLP-1 receptor agonist"
    if row["hba1c"] >= 6.5:
        return "Metformin"
    return "Lifestyle and monitoring"


def main():
    np.random.seed(RANDOM_SEED)
    DATA_DIR.mkdir(exist_ok=True)

    age = np.random.randint(30, 86, size=N_ROWS)
    bmi = np.clip(np.random.normal(loc=31, scale=6, size=N_ROWS), 18, 52)
    hba1c = np.clip(np.random.normal(loc=8.1, scale=1.9, size=N_ROWS), 5.0, 13.5)
    fasting_glucose = np.clip(
        35 + hba1c * 24 + np.random.normal(loc=0, scale=28, size=N_ROWS),
        75,
        380,
    )
    systolic_bp = np.clip(np.random.normal(loc=132, scale=20, size=N_ROWS), 90, 210)
    diastolic_bp = np.clip(np.random.normal(loc=82, scale=12, size=N_ROWS), 55, 125)

    has_ckd = np.random.binomial(1, p=np.clip((age - 35) / 300 + 0.08, 0.06, 0.28))
    has_cvd = np.random.binomial(1, p=np.clip((age - 35) / 260 + 0.06, 0.05, 0.32))
    is_obese = (bmi >= 30).astype(int)
    on_metformin = np.random.binomial(1, p=np.where(hba1c >= 6.5, 0.58, 0.18))

    data = pd.DataFrame(
        {
            "age": age,
            "bmi": np.round(bmi, 1),
            "hba1c": np.round(hba1c, 1),
            "fasting_glucose": np.round(fasting_glucose, 0).astype(int),
            "systolic_bp": np.round(systolic_bp, 0).astype(int),
            "diastolic_bp": np.round(diastolic_bp, 0).astype(int),
            "has_ckd": has_ckd,
            "has_cvd": has_cvd,
            "is_obese": is_obese,
            "on_metformin": on_metformin,
        }
    )

    data["treatment_label"] = data.apply(choose_treatment, axis=1)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(data)} synthetic rows to {OUTPUT_PATH}")
    print("\nTreatment label counts:")
    print(data["treatment_label"].value_counts())


if __name__ == "__main__":
    main()
