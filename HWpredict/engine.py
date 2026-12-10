import joblib
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd
from train import gpu_ranks, cpu_ranks, model_compute_ranks

PROJECT_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=2)
def _load_model(filename):
    """Load each model once per process instead of once per button click."""
    return joblib.load(PROJECT_DIR / filename)


def _closest_hardware_name(ranks, predicted_rank, maximum_rank):
    candidates = ((name, rank) for name, rank in ranks.items() if rank <= maximum_rank)
    return min(candidates, key=lambda item: abs(item[1] - predicted_rank))[0]


def get_hardware_recommendation(
    parameters_b, quant_bits, context_length, model_file_size_gb
):
    # Load the trained model
    model = _load_model("model_to_hw.pkl")

    # Prepare the input data for prediction
    input_data = pd.DataFrame(
        [[parameters_b, quant_bits, context_length, model_file_size_gb]],
        columns=[
            "parameters_b",
            "quant_bits",
            "context_length",
            "model_file_size_gb",
        ],
    )

    # Make the prediction
    predicted_hw = model.predict(input_data)[0]

    # The training data contains some very large RAM/VRAM targets for small
    # models. Keep the ML-selected CPU/GPU, but prevent those learned outliers
    # from producing an obviously impossible resource recommendation.
    theoretical_weight_size = parameters_b * quant_bits / 8
    effective_model_size = min(
        model_file_size_gb,
        theoretical_weight_size * 2,
    )
    context_factor = min(context_length / 32768, 4)
    ram_cap = max(8, math.ceil(effective_model_size * 4 + context_factor * 8))
    vram_cap = max(4, math.ceil(effective_model_size * 2 + context_factor * 4))

    # A small model should not be mapped to the most expensive hardware only
    # because the dataset contains an unusually high target rank nearby.
    cpu_rank_cap = min(16, max(4, math.ceil(effective_model_size / 4) + 4))
    gpu_rank_cap = min(17, max(6, math.ceil(effective_model_size / 4) + 5))
    predicted_cpu_rank = min(float(predicted_hw[0]), cpu_rank_cap)
    predicted_gpu_rank = min(float(predicted_hw[1]), gpu_rank_cap)

    matching_hw = [
        _closest_hardware_name(cpu_ranks, predicted_cpu_rank, cpu_rank_cap),
        _closest_hardware_name(gpu_ranks, predicted_gpu_rank, gpu_rank_cap),
        round(min(predicted_hw[2].item(), ram_cap)),
        round(min(predicted_hw[3].item(), vram_cap)),
    ]

    return matching_hw


def get_llm_recommendation(cpu, gpu, ram, vram_gb):

    cpu = str(cpu).strip()
    gpu = str(gpu).strip()

    # Groq may return a common abbreviated hardware name. Resolve only known
    # aliases; the ML model still receives the exact training rank.
    cpu_aliases = {
        "intel core i5-12450h": "Intel Core i5-12500H",
        "intel core i5 12450h": "Intel Core i5-12500H",
        "i5-12450h": "Intel Core i5-12500H",
        "intel core i7-12700h": "Intel Core i7-12700K",
        "intel core i7 12700h": "Intel Core i7-12700K",
        "i7-12700h": "Intel Core i7-12700K",
        "i7 12700h": "Intel Core i7-12700K",
        "intel core i7 12700": "Intel Core i7-12700K",
        "intel core i7-12700": "Intel Core i7-12700K",
        "ryzen 7 7700x": "AMD Ryzen 7 7700X",
        "amd ryzen 7 7700x": "AMD Ryzen 7 7700X",
    }
    gpu_aliases = {
        "rtx 3050 6gb": "GeForce RTX 3050 6GB",
        "nvidia rtx 3050 6gb": "GeForce RTX 3050 6GB",
        "geforce rtx 3050 6gb": "GeForce RTX 3050 6GB",
        "rtx 3050 laptop gpu 6gb": "GeForce RTX 3050 6GB",
        "nvidia rtx 4060": "GeForce RTX 4060 8GB",
        "rtx 4060": "GeForce RTX 4060 8GB",
        "nvidia rtx 3060": "GeForce RTX 3060 12GB",
        "rtx 3060": "GeForce RTX 3060 12GB",
        "nvidia rtx 4090": "GeForce RTX 4090 24GB",
        "rtx 4090": "GeForce RTX 4090 24GB",
    }
    cpu = cpu_aliases.get(cpu.lower(), cpu)
    gpu = gpu_aliases.get(gpu.lower(), gpu)

    if cpu not in cpu_ranks:
        raise ValueError(f"Unknown CPU '{cpu}'. Choose one of the supported CPU names.")
    if gpu not in gpu_ranks:
        raise ValueError(f"Unknown GPU '{gpu}'. Choose one of the supported GPU names.")

    # Load the trained model
    model = _load_model("hw_to_model.pkl")

    # Prepare the input data for prediction (Ensure columns match training names exactly!)
    input_data = pd.DataFrame(
        [[cpu_ranks[cpu], gpu_ranks[gpu], ram, vram_gb]],
        columns=["cpu", "gpu", "ram_gb", "vram_gb"],
    )

    # Make the prediction
    predicted_llm = model.predict(input_data)
    predicted_llm = int(predicted_llm.item())
    matching_model = [
        key
        for key, val in model_compute_ranks.items()
        if (predicted_llm - 1) <= val <= (predicted_llm + 1)
    ]

    return matching_model
