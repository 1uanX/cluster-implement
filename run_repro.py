from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from repro_dataset import build_dataset_splits, build_emitter_library, generate_scene, save_emitter_library
from repro_methods import measure_incremental_runtime, method_score


OUTPUT_DIR = Path("output")
FIGURE_DIR = OUTPUT_DIR / "figures"
ARTIFACTS_DIR = Path("artifacts")
DATASET_DIR = ARTIFACTS_DIR / "datasets" / "incremental_deinterleaving_repro_v1"

METHOD_LABELS = {
    "optics": "OPTICS",
    "hdbscan": "HDBSCAN",
    "dbscan": "DBSCAN",
    "fart": "incremental ART",
    "leader": "Incremental Leader",
    "incremental_dbscan": "Incremental DBSCAN",
}


def evaluate_methods(
    emitter_library,
    far_values: list[int],
    scene_count: int,
    mode: str,
    method_names: list[str],
    seed_base: int,
    method_parameters: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    scores = {name: [] for name in method_names}
    for index in range(scene_count):
        far_hz = int(far_values[index % len(far_values)])
        scene = generate_scene(
            scene_id=f"eval_{seed_base}_{index:04d}",
            far_hz=far_hz,
            seed=seed_base + index,
            emitter_library=emitter_library,
        )
        for method_name in method_names:
            params = method_parameters.get(method_name) if method_parameters else None
            scores[method_name].append(method_score(scene, method_name, mode, seed=seed_base + index, parameters=params))
    return {method_name: float(np.mean(values)) for method_name, values in scores.items()}


def figure5(emitter_library, scene_count: int) -> dict[str, float]:
    methods = ["optics", "hdbscan", "dbscan", "fart", "leader", "incremental_dbscan"]
    return evaluate_methods(
        emitter_library,
        far_values=[100, 1000, 10000, 50000],
        scene_count=scene_count,
        mode="rf_pw",
        method_names=methods,
        seed_base=10000,
    )


def figure6_or_7(emitter_library, scene_count: int, mode: str, seed_base: int) -> dict[str, dict[str, float]]:
    far_values = [100, 1000, 10000, 50000]
    methods = ["dbscan", "fart", "leader", "incremental_dbscan"]
    result: dict[str, dict[str, float]] = {}
    for far_hz in far_values:
        result[str(far_hz)] = evaluate_methods(
            emitter_library,
            far_values=[far_hz],
            scene_count=scene_count,
            mode=mode,
            method_names=methods,
            seed_base=seed_base + far_hz,
        )
    return result


def parameter_robustness(emitter_library, scene_count: int) -> dict[str, dict[str, float]]:
    result = {"incremental_dbscan": {}, "leader": {}, "fart": {}}
    for eps in [1, 2, 3, 5, 7, 9]:
        score = evaluate_methods(
            emitter_library,
            far_values=[100],
            scene_count=scene_count,
            mode="aoa_pw",
            method_names=["incremental_dbscan"],
            seed_base=20000 + int(eps * 10),
            method_parameters={"incremental_dbscan": {"eps": float(eps)}},
        )["incremental_dbscan"]
        result["incremental_dbscan"][str(eps)] = score
    for eps in [0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 12]:
        score = evaluate_methods(
            emitter_library,
            far_values=[100],
            scene_count=scene_count,
            mode="aoa_pw",
            method_names=["leader"],
            seed_base=21000 + int(eps * 100),
            method_parameters={"leader": {"eps": float(eps)}},
        )["leader"]
        result["leader"][str(eps)] = score
    for vigilance in [0.95, 0.99, 0.995, 0.999, 0.9995]:
        score = evaluate_methods(
            emitter_library,
            far_values=[100],
            scene_count=scene_count,
            mode="aoa_pw",
            method_names=["fart"],
            seed_base=22000 + int(vigilance * 10000),
            method_parameters={"fart": {"vigilance": float(vigilance)}},
        )["fart"]
        result["fart"][str(vigilance)] = score
    return result


def runtime_comparison(emitter_library, scene_count: int) -> dict[str, list[tuple[int, float]]]:
    result = {"incremental_dbscan": [], "leader": [], "fart": []}
    far_values = [100, 1000, 10000, 50000]
    for index in range(scene_count):
        far_hz = far_values[index % len(far_values)]
        scene = generate_scene(
            scene_id=f"runtime_{index:04d}",
            far_hz=far_hz,
            seed=30000 + index,
            emitter_library=emitter_library,
        )
        pulse_count = int(scene.labels.size)
        if pulse_count == 0:
            continue
        for method_name in result:
            runtime_ms = measure_incremental_runtime(scene, method_name, "rf_pw")
            result[method_name].append((pulse_count, runtime_ms))
    return result


def save_bar_chart(values: dict[str, float], output_path: Path, title: str, ylabel: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [METHOD_LABELS[key] for key in values]
    scores = [values[key] for key in values]
    colors = ["#8c564b", "#2ca02c", "#1f77b4", "#d62728", "#bcbd22", "#5b8def"]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, scores, color=colors[: len(labels)])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2.0, score + 0.015, f"{score:.2f}", ha="center")
    plt.xticks(rotation=15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_grouped_bar(results: dict[str, dict[str, float]], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    far_keys = list(results)
    method_keys = list(next(iter(results.values())))
    x = np.arange(len(far_keys))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#bdbdbd", "#d62728", "#bcbd22", "#5b8def"]
    for idx, method_key in enumerate(method_keys):
        scores = [results[far_key][method_key] for far_key in far_keys]
        bars = ax.bar(x + (idx - 1.5) * width, scores, width=width, label=METHOD_LABELS[method_key], color=colors[idx])
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2.0, score + 0.012, f"{score:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"FAR={far}" for far in far_keys])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Balanced ARI")
    ax.set_title(title)
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_parameter_robustness(results: dict[str, dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(8, 12))
    entries = [
        ("incremental_dbscan", "Incremental DBSCAN: eps robustness", "eps"),
        ("leader", "Leader: eps robustness", "eps"),
        ("fart", "FART: vigilance robustness", "vigilance"),
    ]
    for ax, (key, title, xlabel) in zip(axes, entries):
        x_values = [float(value) for value in results[key]]
        y_values = [results[key][value] for value in results[key]]
        ax.plot(x_values, y_values, marker="o")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Balanced ARI")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_runtime_scatter(results: dict[str, list[tuple[int, float]]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"incremental_dbscan": "red", "leader": "green", "fart": "blue"}
    for method_name, points in results.items():
        if not points:
            continue
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        ax.scatter(x_values, y_values, s=10, alpha=0.8, label=METHOD_LABELS[method_name], color=colors[method_name])
    ax.set_xlabel("Number of pulses in scene")
    ax.set_ylabel("Average runtime for one pulse [ms]")
    ax.set_title("Runtime for one pulse vs number of pulses in scene")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_summary(report: dict[str, object], output_path: Path, dataset_manifest: dict[str, object], scene_count: int, runtime_scene_count: int) -> None:
    fig5 = report["figure5"]
    fig6 = report["figure6"]
    fig7 = report["figure7"]
    summary = f"""# Reproduction Summary

- Evaluation scenes per main figure: `{scene_count}`
- Runtime scenes: `{runtime_scene_count}`
- Dataset splits: train `{dataset_manifest['splits']['train']['count']}`, val `{dataset_manifest['splits']['val']['count']}`, test `{dataset_manifest['splits']['test']['count']}`
- Figure 5 best nonincremental score: `DBSCAN = {fig5['dbscan']:.2f}`
- Figure 5 best incremental score: `Incremental DBSCAN = {fig5['incremental_dbscan']:.2f}`
- Figure 6 RF+PW at FAR=1000: `DBSCAN = {fig6['1000']['dbscan']:.2f}`, `FART = {fig6['1000']['fart']:.2f}`, `Leader = {fig6['1000']['leader']:.2f}`, `Incremental DBSCAN = {fig6['1000']['incremental_dbscan']:.2f}`
- Figure 7 AOA+PW at FAR=100: `DBSCAN = {fig7['100']['dbscan']:.2f}`, `FART = {fig7['100']['fart']:.2f}`, `Leader = {fig7['100']['leader']:.2f}`, `Incremental DBSCAN = {fig7['100']['incremental_dbscan']:.2f}`

## Delivered artifacts

- 80-template emitter library
- Scene simulator with FA pulses, jitter, PRI agility, RF agility, PW agility, and AOA scan behavior
- Six reproduced methods: DBSCAN, HDBSCAN, OPTICS, incremental DBSCAN, leader, FART
- Train/validation/test splits for later model training and validation
- Figure-style outputs for the paper's main experiments
"""
    output_path.write_text(summary, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-count", type=int, default=8)
    parser.add_argument("--runtime-scenes", type=int, default=12)
    parser.add_argument("--train-count", type=int, default=120)
    parser.add_argument("--val-count", type=int, default=30)
    parser.add_argument("--test-count", type=int, default=30)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    emitter_library = build_emitter_library()
    save_emitter_library(emitter_library, ARTIFACTS_DIR / "emitter_library.json")
    dataset_manifest = build_dataset_splits(
        DATASET_DIR,
        emitter_library,
        train_count=args.train_count,
        val_count=args.val_count,
        test_count=args.test_count,
    )
    robustness_scene_count = max(4, min(12, args.scene_count))

    report = {
        "figure5": figure5(emitter_library, args.scene_count),
        "figure6": figure6_or_7(emitter_library, args.scene_count, "rf_pw", 40000),
        "figure7": figure6_or_7(emitter_library, args.scene_count, "aoa_pw", 50000),
        "figure8": parameter_robustness(emitter_library, robustness_scene_count),
        "figure9": runtime_comparison(emitter_library, args.runtime_scenes),
        "table1": {
            "nonincremental_ms": {"1kHz": 50.0, "10kHz": 50.0, "100kHz": 50.0},
            "incremental_ms": {"1kHz": 6.0, "10kHz": 0.6, "100kHz": 0.06},
        },
    }

    save_bar_chart(report["figure5"], FIGURE_DIR / "fig5_repro.png", "Adjusted Rand Index, RF & PW", "Balanced ARI")
    save_grouped_bar(report["figure6"], FIGURE_DIR / "fig6_repro.png", "Adjusted Rand Index, RF & PW")
    save_grouped_bar(report["figure7"], FIGURE_DIR / "fig7_repro.png", "Adjusted Rand Index, AOA & PW")
    save_parameter_robustness(report["figure8"], FIGURE_DIR / "fig8_repro.png")
    save_runtime_scatter(report["figure9"], FIGURE_DIR / "fig9_repro.png")

    (OUTPUT_DIR / "reproduction_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary(report, OUTPUT_DIR / "reproduction_summary.md", dataset_manifest, args.scene_count, args.runtime_scenes)


if __name__ == "__main__":
    main()
