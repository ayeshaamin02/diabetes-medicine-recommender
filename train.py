import json
import os
from pathlib import Path

DATA_PATH = Path("data/synthetic_diabetes_data.csv")
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")
MPL_CONFIG_DIR = Path(".matplotlib_cache")

MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import joblib
import matplotlib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

matplotlib.use("Agg")

import matplotlib.pyplot as plt

NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hba1c",
    "fasting_glucose",
    "systolic_bp",
    "diastolic_bp",
]

BINARY_FEATURES = [
    "has_ckd",
    "has_cvd",
    "is_obese",
    "on_metformin",
]

TARGET = "treatment_label"
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES


def prepare_features(data, scaler=None, fit_scaler=False):
    numeric_data = data[NUMERIC_FEATURES]
    binary_data = data[BINARY_FEATURES].reset_index(drop=True)

    if fit_scaler:
        scaler = StandardScaler()
        scaled_numeric = scaler.fit_transform(numeric_data)
    else:
        scaled_numeric = scaler.transform(numeric_data)

    scaled_numeric_df = pd.DataFrame(scaled_numeric, columns=NUMERIC_FEATURES)
    features = pd.concat([scaled_numeric_df, binary_data], axis=1)
    return features, scaler


def evaluate_model(name, model, x_test, y_test):
    predictions = model.predict(x_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="weighted",
        zero_division=0,
    )

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    }


def save_confusion_matrix_plot(matrix, labels, best_model_name):
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            cell_value = matrix[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                cell_value,
                ha="center",
                va="center",
                color="white" if cell_value > matrix.max() / 2 else "black",
            )

    ax.set_title(f"Confusion Matrix - {best_model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = abs(model.coef_).mean(axis=0)
    else:
        return None

    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )


def save_feature_importance_plot(feature_importance):
    plot_data = feature_importance.sort_values(by="importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(plot_data["feature"], plot_data["importance"], color="#3274a1")
    ax.set_title("Feature Importance - Best Model")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Synthetic data not found. Run `python generate_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data[TARGET])

    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        data[FEATURES],
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    x_train, scaler = prepare_features(x_train_raw, fit_scaler=True)
    x_test, _ = prepare_features(x_test_raw, scaler=scaler, fit_scaler=False)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=80,
            max_depth=8,
            random_state=42,
            class_weight="balanced",
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.08,
            max_depth=2,
            random_state=42,
        ),
    }

    comparison_rows = []
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        trained_models[name] = model
        comparison_rows.append(evaluate_model(name, model, x_test, y_test))
        print(f"Finished {name}.")

    comparison = pd.DataFrame(comparison_rows).sort_values(
        by="f1_weighted",
        ascending=False,
    )
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("Saved model comparison metrics.")

    best_model_name = comparison.iloc[0]["model"]
    best_model = trained_models[best_model_name]

    predictions = best_model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)
    labels = label_encoder.classes_

    class_report = classification_report(
        y_test,
        predictions,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(class_report).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv"
    )
    print("Saved classification report.")

    prediction_output = x_test_raw.copy()
    prediction_output["true_label"] = label_encoder.inverse_transform(y_test)
    prediction_output["predicted_label"] = label_encoder.inverse_transform(predictions)
    prediction_output.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    print("Saved test-set predictions.")

    save_confusion_matrix_plot(matrix, labels, best_model_name)
    print("Saved confusion matrix plot.")

    feature_importance = get_feature_importance(best_model, FEATURES)
    if feature_importance is not None:
        feature_importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
        save_feature_importance_plot(feature_importance)
        print("Saved feature importance outputs.")

    metadata = {
        "project": "diabetes-medicine-recommender",
        "data_path": str(DATA_PATH),
        "total_rows": int(len(data)),
        "train_rows": int(len(x_train_raw)),
        "test_rows": int(len(x_test_raw)),
        "test_size": 0.2,
        "random_state": 42,
        "stratified_split": True,
        "features": FEATURES,
        "target": TARGET,
        "models_trained": list(models.keys()),
        "best_model": best_model_name,
        "selection_metric": "f1_weighted",
        "label_classes": labels.tolist(),
    }
    with open(RESULTS_DIR / "run_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("Saved run metadata.")

    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")
    print("Saved model artifacts.")

    print("\nModel comparison:")
    print(comparison)
    print(f"\nBest model: {best_model_name}")
    print(f"Saved results to {RESULTS_DIR}")
    print(f"Saved model files to {MODELS_DIR}")


if __name__ == "__main__":
    main()
