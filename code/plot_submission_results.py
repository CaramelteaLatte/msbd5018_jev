#!/usr/bin/env python3
"""Draw submission figures from saved test aggregates, without model API calls."""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "qwen": "qwen3.8-max",
    "deepseek": "deepseek-v4.1-flash-1017",
    "kimi": "kimi-k3.1-pro",
}
NAMES = {"qwen": "Qwen", "deepseek": "DeepSeek", "kimi": "Kimi"}
ORDER = ["jev_only"] + [
    f"{kind}/{alias}" for alias in MODELS for kind in ("llm_only", "cascade")
]
LABELS = {"jev_only": "JEV only"}
for alias, name in NAMES.items():
    LABELS[f"llm_only/{alias}"] = f"{name} only"
    LABELS[f"cascade/{alias}"] = f"JEV + {name}"
COLORS = {"jev_only": "#2864A5", "llm_only": "#D47B29", "cascade": "#248976"}


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def load_results(folder, vitaminc=False):
    """Check plotted CSV scores against the independently saved detailed metrics."""
    with (ROOT / folder / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    detailed = read_json(f"{folder}/metrics.json")
    result = {}
    for row in rows:
        if vitaminc:
            model = row["llm_model"]
            key = row["method"] + (f":{model}" if model else "")
            alias = next((a for a, m in MODELS.items() if m == model), None)
            scenario = f"{row['method']}/{alias}" if alias else "jev_only"
            metric = "accuracy_all"
        else:
            key = scenario = row["scenario"]
            metric = "hallucination_f1"
        if int(row["samples"]) != detailed[key]["samples"]:
            raise ValueError(f"Sample count mismatch: {scenario}")
        if not math.isclose(float(row[metric]), detailed[key][metric], abs_tol=1e-12):
            raise ValueError(f"Score mismatch: {scenario}")
        result[scenario] = row
    if set(result) != set(ORDER):
        raise ValueError("Expected all seven standalone/cascade scenarios")
    return result


def clean_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E4E8EE", linewidth=0.7)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#B5BDCA")
    ax.tick_params(axis="y", length=0)


def plot_scores(vitamin, ragtruth, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0))
    panels = [
        (vitamin, "accuracy_all", "A. VitaminC v2 | 2,000 test examples", "Accuracy (%)"),
        (ragtruth, "hallucination_f1", "B. RAGTruth QA | 875 test responses", "Hallucination-class F1 (%)"),
    ]
    for ax, (rows, metric, title, xlabel) in zip(axes, panels):
        labels = [LABELS[s] for s in ORDER]
        values = [100 * float(rows[s][metric]) for s in ORDER]
        colors = [COLORS[s.split("/")[0]] for s in ORDER]
        if metric == "hallucination_f1":
            labels.append("Always predict no hallucination")
            values.append(0.0)
            colors.append("#919AA6")
        ax.barh(range(len(values)), values, color=colors, height=0.62)
        for y, value in enumerate(values):
            ax.text(value + 1.0, y, f"{value:.2f}", va="center", fontsize=10)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.35, -0.7)
        ax.set_xlim(0, 100)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Evaluation method")
        ax.set_title(title, loc="left", fontsize=12, pad=14, weight="bold")
        clean_axis(ax)
    fig.legend(
        handles=[Patch(color=COLORS[k], label=v) for k, v in
                 [("jev_only", "JEV baseline"), ("llm_only", "LLM baseline"), ("cascade", "Fixed cascade")]],
        loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=3, frameon=False,
    )
    fig.text(0.5, 0.025, "Higher is better. Panels use different tasks and metrics; compare methods within each panel.",
             ha="center", fontsize=10, color="#485466")
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.21, top=0.91, wspace=0.65)
    fig.savefig(out / "result_test_scores.png", dpi=200, facecolor="white")
    plt.close(fig)


def plot_differences(out):
    vitamin = read_json("code/final_eval_results_v2/bootstrap.json")
    ragtruth = read_json("code/ragtruth_final_results/bootstrap.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, dataset in zip(axes, ("VitaminC v2", "RAGTruth QA")):
        for y, (alias, model) in enumerate(MODELS.items()):
            if dataset == "VitaminC v2":
                record = vitamin[f"cascade:{model}"]
                point = record["difference_accuracy"] * 100
            else:
                record = ragtruth[f"cascade/{alias}"]["hallucination_f1"]
                point = record["difference"] * 100
            low, high = record["ci95_low"] * 100, record["ci95_high"] * 100
            ax.errorbar(point, y, xerr=[[point - low], [high - point]],
                        fmt="o", color=COLORS["cascade"], capsize=5, markersize=6, linewidth=2)
            ax.text(-2.9, y + 0.29, f"{point:+.2f}  [{low:+.2f}, {high:+.2f}]", fontsize=9, color="#485466")
        ax.axvline(0, color="#596575", linestyle="--", linewidth=1)
        ax.set_yticks(range(3), [f"JEV + {NAMES[a]}" for a in MODELS])
        ax.set_ylim(2.65, -0.6)
        ax.set_xlim(-3, 1.5)
        ax.set_ylabel("Fixed cascade")
        metric = "Accuracy" if dataset == "VitaminC v2" else "Hallucination F1"
        groups = "291 pages" if dataset == "VitaminC v2" else "150 question sources"
        ax.set_title(f"{dataset} | {groups}", loc="left", fontsize=12, pad=14, weight="bold")
        ax.set_xlabel(f"{metric} difference vs. JEV (percentage points)")
        clean_axis(ax)
    fig.text(0.5, 0.065, "Point: cascade minus JEV. Whiskers: 95% paired cluster bootstrap interval (10,000 resamples).",
             ha="center", fontsize=10)
    fig.text(0.5, 0.025, "Left of zero: lower score. Right of zero: higher score. An interval crossing zero does not establish equivalence.",
             ha="center", fontsize=9, color="#485466")
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.24, top=0.87, wspace=0.45)
    fig.savefig(out / "result_cascade_differences.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    vitamin = load_results("code/final_eval_results_v2", vitaminc=True)
    ragtruth = load_results("code/ragtruth_final_results")
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    plot_scores(vitamin, ragtruth, out)
    plot_differences(out)
    print("Wrote assets/result_test_scores.png and assets/result_cascade_differences.png; no API calls.")


if __name__ == "__main__":
    main()
