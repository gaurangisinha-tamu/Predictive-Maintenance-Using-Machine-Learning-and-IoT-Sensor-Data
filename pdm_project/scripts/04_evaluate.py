"""Phase IV step 1: aggregate baseline + deep results, render comparison figures."""
from __future__ import annotations

import _bootstrap  # noqa: F401
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdm.utils import ensure_dir, load_config, save_json, setup_logging

log = logging.getLogger("evaluate")


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as fh:
        return json.load(fh)


def make_summary(baseline: dict, deep: dict) -> dict:
    summary: dict = {}
    subsets = sorted(set(baseline.keys()) | set(deep.keys()))
    for s in subsets:
        entry: dict = {}
        if s in baseline:
            entry["random_forest"] = baseline[s]["random_forest"]
            entry["logreg"] = baseline[s]["logreg"]
        if s in deep:
            for name, blob in deep[s].items():
                entry[name] = blob["metrics"]
        summary[s] = entry
    return summary


def regression_table_md(summary: dict) -> str:
    """Markdown table comparing RUL-regression metrics across subsets and models."""
    metrics_to_show = ["mae", "rmse", "r2", "nasa_score"]
    model_keys = ["random_forest", "cnn1d", "lstm", "gru"]
    rows: list[str] = []
    rows.append("| Subset | Model | MAE | RMSE | R^2 | NASA score |")
    rows.append("|---|---|---:|---:|---:|---:|")
    for subset, entry in sorted(summary.items()):
        for m in model_keys:
            if m in entry:
                e = entry[m]
                rows.append(
                    f"| {subset} | {m} | "
                    f"{e['mae']:.2f} | {e['rmse']:.2f} | "
                    f"{e['r2']:.3f} | {e['nasa_score']:.1f} |"
                )
    return "\n".join(rows)


def classification_table_md(summary: dict) -> str:
    rows: list[str] = []
    rows.append("| Subset | Acc | Precision | Recall | F1 | ROC-AUC |")
    rows.append("|---|---:|---:|---:|---:|---:|")
    for subset, entry in sorted(summary.items()):
        if "logreg" in entry:
            e = entry["logreg"]
            roc = e.get("roc_auc", float("nan"))
            rows.append(
                f"| {subset} | {e['accuracy']:.3f} | {e['precision']:.3f} | "
                f"{e['recall']:.3f} | {e['f1']:.3f} | {roc:.3f} |"
            )
    return "\n".join(rows)


def plot_bar_metric(summary: dict, metric: str, ylabel: str, out: Path) -> None:
    model_keys = ["random_forest", "cnn1d", "lstm", "gru"]
    subsets = sorted(summary.keys())
    width = 0.18
    x = np.arange(len(subsets))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, m in enumerate(model_keys):
        vals = [summary[s].get(m, {}).get(metric, np.nan) for s in subsets]
        ax.bar(x + i * width, vals, width=width, label=m)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(subsets)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by model and subset")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_training_curves(deep: dict, out_dir: Path) -> None:
    for subset, blob in deep.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, info in blob.items():
            history = info.get("history", {})
            if "val_loss" in history:
                ax.plot(history["val_loss"], label=f"{name} val")
            if "train_loss" in history:
                ax.plot(history["train_loss"], linestyle="--", alpha=0.6, label=f"{name} train")
        ax.set_title(f"{subset}: training curves (MSE)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
        ax.grid(linestyle=":", alpha=0.6)
        fig.tight_layout()
        fig.savefig(out_dir / f"curves_{subset}.png", dpi=130)
        plt.close(fig)


def plot_alert_tradeoff(deep: dict, out_dir: Path) -> None:
    for subset, blob in deep.items():
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax2 = ax1.twinx()
        for name, info in blob.items():
            tradeoff = info.get("alert_tradeoff", [])
            if not tradeoff:
                continue
            thr = [t["threshold"] for t in tradeoff]
            f1 = [t["f1"] for t in tradeoff]
            lead = [t["mean_lead_time"] for t in tradeoff]
            ax1.plot(thr, f1, marker="o", label=f"{name} F1")
            ax2.plot(thr, lead, marker="x", linestyle="--", alpha=0.7, label=f"{name} lead")
        ax1.set_xlabel("RUL alert threshold (cycles)")
        ax1.set_ylabel("F1 of alert vs. truth")
        ax2.set_ylabel("Mean lead time of true alerts (cycles)")
        ax1.set_title(f"{subset}: alert F1 vs. lead time")
        ax1.grid(linestyle=":", alpha=0.6)
        lines, labels = ax1.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + l2, labels + lb2, fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / f"alerts_{subset}.png", dpi=130)
        plt.close(fig)


def main() -> None:
    setup_logging()
    cfg = load_config()
    reports_dir = Path(cfg["output"]["reports_dir"])
    figures_dir = ensure_dir(cfg["output"]["figures_dir"])

    baseline = _read(reports_dir / "baseline_results.json")
    deep = _read(reports_dir / "deep_results.json")

    summary = make_summary(baseline, deep)
    save_json(reports_dir / "results.json", summary)

    md_path = reports_dir / "metrics_tables.md"
    with open(md_path, "w") as fh:
        fh.write("# Aggregated metrics\n\n")
        fh.write("## RUL regression\n\n")
        fh.write(regression_table_md(summary))
        fh.write("\n\n## Failure-within-horizon classification (logistic regression)\n\n")
        fh.write(classification_table_md(summary))
        fh.write("\n")

    plot_bar_metric(summary, "rmse", "Test RMSE (cycles)", figures_dir / "rmse_by_model.png")
    plot_bar_metric(summary, "mae", "Test MAE (cycles)", figures_dir / "mae_by_model.png")
    plot_bar_metric(summary, "nasa_score", "NASA score (lower is better)",
                    figures_dir / "nasa_score_by_model.png")
    if deep:
        plot_training_curves(deep, figures_dir)
        plot_alert_tradeoff(deep, figures_dir)

    log.info("Wrote %s and figures under %s", md_path, figures_dir)


if __name__ == "__main__":
    main()
