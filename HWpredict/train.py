import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "llm_hardware.csv"
DEFAULT_METRICS_DIR = PROJECT_DIR / "metrics"
DEFAULT_PROCESSED_DIR = PROJECT_DIR / "processed_data"

MODEL_FEATURES = ["parameters_b", "quant_bits", "context_length", "model_file_size_gb"]
HARDWARE_FEATURES = ["cpu", "gpu", "ram_gb", "vram_gb"]
HARDWARE_TARGETS = ["cpu", "gpu", "ram_gb", "vram_gb"]


gpu_ranks = {
    "GeForce GTX 1650": 0,
    "GeForce RTX 3050 4GB": 1,
    "GeForce RTX 4050 Laptop": 2,
    "GeForce RTX 3050 6GB": 3,
    "GeForce RTX 4050 Desktop": 4,
    "Apple M2 Pro GPU (Unified)": 5,
    "GeForce RTX 3060 12GB": 6,
    "Apple M4 Pro GPU (Unified)": 7,
    "GeForce RTX 4060 8GB": 8,
    "GeForce RTX 4060 Ti 16GB": 9,
    "Apple M3 Max GPU (Unified)": 10,
    "GeForce RTX 4070 12GB": 11,
    "GeForce RTX 3090 24GB": 12,
    "GeForce RTX 4080 16GB": 13,
    "GeForce RTX 4090 24GB": 14,
    "RTX 6000 Ada 48GB": 15,
    "NVIDIA A100 80GB PCIe": 16,
    "NVIDIA H100 80GB SXM5": 17,
}

cpu_ranks = {
    "AMD EPYC 9654": 16,
    "AMD EPYC 7763": 15,
    "Intel Xeon w7-2495X": 14,
    "Intel Core i9-14900K": 13,
    "Intel Core i9-13900K": 12,
    "Intel Core i7-14700K": 11,
    "Intel Core i7-13700K": 10,
    "Apple M3 Max (14-core)": 9,
    "AMD Ryzen 9 5950X": 8,
    "Apple M4 Pro (12-core)": 7,
    "AMD Ryzen 7 7700X": 6,
    "Intel Core i7-12700K": 5,
    "Apple M2 Pro (10-core)": 4,
    "Intel Core i7-13700H": 3,
    "Intel Core i5-12500H": 2,
    "Intel Core i5-11400H": 1,
    "AMD Ryzen 5 5600H": 0,
}

model_compute_ranks = {
    "DeepSeek-R1 Full 671B (MoE)": 32,
    "Llama 3.1 405B Instruct": 31,
    "DeepSeek-V3 235B (MoE)": 30,
    "GPT-OSS 120B": 29,
    "DeepSeek-R1 Distill Llama 70B": 28,
    "Llama 3.3 70B Instruct": 27,
    "Nous Hermes 2 Mixtral 8x7B": 26,
    "Qwen 2.5 32B Instruct": 25,
    "DeepSeek-R1 Distill Qwen 32B": 24,
    "Qwen3 30B": 23,
    "Qwen 3.5 27B Instruct": 22,
    "Mistral Small 3.1 24B": 21,
    "GPT-OSS 20B": 20,
    "Qwen 3.5 35B-A3B Instruct": 19,
    "DeepSeek-R1 Distill Qwen 14B": 18,
    "Qwen 2.5 14B Instruct": 17,
    "Mistral Nemo 12B": 16,
    "Qwen 3.2 9B Instruct": 15,
    "Qwen 2.5 VL 8.5B": 14,
    "DeepSeek-R1 Distill Llama 8B": 13,
    "Llama 3.1 8B Instruct": 12,
    "Qwen3 8B": 11,
    "Qwen 2.5 7B Instruct": 10,
    "DeepSeek-R1 Distill Qwen 7B": 9,
    "Mistral 7B Instruct v0.3": 8,
    "H2O-Danube3-4B": 7,
    "Phi-3.5 Mini 3.8B": 6,
    "Llama 3.2 3B Instruct": 5,
    "Qwen 2.5 3B Instruct": 4,
    "SmolLM2 1.7B": 3,
    "Qwen 2.5 1.5B Instruct": 2,
    "H2O-Danube3-500M": 1,
    "SmolLM2 360M": 0,
}


def prepare_dataset(dataset_path=DEFAULT_DATASET, processed_dir=DEFAULT_PROCESSED_DIR):
    """Encode ranks and aggregate conflicting duplicate inputs by median target."""
    df = pd.read_csv(dataset_path)

    df["gpu"] = df["gpu"].map(gpu_ranks)
    df["cpu"] = df["cpu"].map(cpu_ranks)
    df["llm_model"] = df["llm_model"].map(model_compute_ranks)

    mapped_columns = ["cpu", "gpu", "llm_model"]
    if df[mapped_columns].isna().any().any():
        missing = {
            column: int(df[column].isna().sum())
            for column in mapped_columns
            if df[column].isna().any()
        }
        raise ValueError(f"Unmapped dataset categories found: {missing}")

    model_to_hw = (
        df.groupby(MODEL_FEATURES, as_index=False, dropna=False)[HARDWARE_TARGETS]
        .median()
        .reset_index(drop=True)
    )
    hardware_to_model = (
        df.groupby(HARDWARE_FEATURES, as_index=False, dropna=False)["llm_model"]
        .median()
        .reset_index(drop=True)
    )

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    model_to_hw.to_csv(processed_dir / "model_to_hardware.csv", index=False)
    hardware_to_model.to_csv(processed_dir / "hardware_to_model.csv", index=False)
    return model_to_hw, hardware_to_model


def _regression_metrics(y_true, y_pred, target_names):
    metrics = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "per_target": {},
    }
    for index, target in enumerate(target_names):
        metrics["per_target"][target] = {
            "mae": float(mean_absolute_error(y_true.iloc[:, index], y_pred[:, index])),
            "rmse": float(
                np.sqrt(mean_squared_error(y_true.iloc[:, index], y_pred[:, index]))
            ),
            "r2": float(r2_score(y_true.iloc[:, index], y_pred[:, index])),
        }
    return metrics


def _save_evaluation_graphs(
    model_to_hw,
    hw_to_model,
    model_y_test,
    hardware_y_test,
    hardware_predictions,
    metrics_dir,
):
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    for index, target in enumerate(HARDWARE_TARGETS):
        plt.scatter(
            model_y_test.iloc[:, index],
            model_to_hw["predictions"][:, index],
            alpha=0.45,
            s=16,
            label=target,
        )
    plt.xlabel("Actual value")
    plt.ylabel("Predicted value")
    plt.title("Model → hardware: actual vs predicted")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(metrics_dir / "model_to_hardware_actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(hardware_y_test, hardware_predictions, alpha=0.5, s=18)
    min_value = min(hardware_y_test.min(), hardware_predictions.min())
    max_value = max(hardware_y_test.max(), hardware_predictions.max())
    plt.plot([min_value, max_value], [min_value, max_value], "--", color="#397bd8")
    plt.xlabel("Actual model rank")
    plt.ylabel("Predicted model rank")
    plt.title("Hardware → model: actual vs predicted rank")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(metrics_dir / "hardware_to_model_actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    indices = np.arange(len(MODEL_FEATURES))
    width = 0.38
    plt.bar(
        indices - width / 2,
        model_to_hw["feature_importances"],
        width,
        label="Model → hardware",
    )
    plt.bar(
        indices + width / 2,
        hw_to_model.feature_importances_,
        width,
        label="Hardware → model",
    )
    plt.xticks(indices, MODEL_FEATURES, rotation=25, ha="right")
    plt.ylabel("Importance")
    plt.title("Feature importance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(metrics_dir / "feature_importance.png", dpi=160)
    plt.close()


def train_models(
    dataset_path=DEFAULT_DATASET,
    metrics_dir=DEFAULT_METRICS_DIR,
    processed_dir=DEFAULT_PROCESSED_DIR,
):
    """Process data, train models, and write metrics/graphs."""
    model_df, hardware_df = prepare_dataset(dataset_path, processed_dir)
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_x = model_df[MODEL_FEATURES]
    model_y = model_df[HARDWARE_TARGETS]
    model_x_train, model_x_test, model_y_train, model_y_test = train_test_split(
        model_x, model_y, test_size=0.2, random_state=42
    )
    model_to_hw = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model_to_hw.fit(model_x_train, model_y_train)
    model_predictions = model_to_hw.predict(model_x_test)

    hardware_x = hardware_df[HARDWARE_FEATURES]
    hardware_y = hardware_df["llm_model"]
    hardware_x_train, hardware_x_test, hardware_y_train, hardware_y_test = (
        train_test_split(hardware_x, hardware_y, test_size=0.2, random_state=42)
    )
    hw_to_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    hw_to_model.fit(hardware_x_train, hardware_y_train)
    hardware_predictions = hw_to_model.predict(hardware_x_test)

    model_metrics = _regression_metrics(
        model_y_test, model_predictions, HARDWARE_TARGETS
    )
    hardware_metrics = {
        "mae": float(mean_absolute_error(hardware_y_test, hardware_predictions)),
        "rmse": float(
            np.sqrt(mean_squared_error(hardware_y_test, hardware_predictions))
        ),
        "r2": float(r2_score(hardware_y_test, hardware_predictions)),
        "exact_rank_accuracy": float(
            np.mean(np.rint(hardware_predictions) == hardware_y_test)
        ),
        "within_one_rank_accuracy": float(
            np.mean(np.abs(hardware_predictions - hardware_y_test) <= 1)
        ),
    }
    metrics = {
        "dataset": {
            "source_rows": int(len(pd.read_csv(dataset_path))),
            "processed_model_to_hardware_rows": int(len(model_df)),
            "processed_hardware_to_model_rows": int(len(hardware_df)),
        },
        "model_to_hardware": model_metrics,
        "hardware_to_model": hardware_metrics,
    }

    with (metrics_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    metric_rows = []
    for model_name, model_result in metrics.items():
        if model_name == "dataset":
            continue
        for metric_name, metric_value in model_result.items():
            if isinstance(metric_value, (int, float)):
                metric_rows.append(
                    {"model": model_name, "metric": metric_name, "value": metric_value}
                )
    pd.DataFrame(metric_rows).to_csv(metrics_dir / "metrics.csv", index=False)

    _save_evaluation_graphs(
        {
            "predictions": model_predictions,
            "feature_importances": model_to_hw.feature_importances_,
        },
        hw_to_model,
        model_y_test,
        hardware_y_test,
        hardware_predictions,
        metrics_dir,
    )

    joblib.dump(model_to_hw, PROJECT_DIR / "model_to_hw.pkl")
    joblib.dump(hw_to_model, PROJECT_DIR / "hw_to_model.pkl")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train_models(), indent=2))
