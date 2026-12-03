"""Render saved evaluation JSON/CSVs without loading a model or retraining."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_evaluation(run_dir, out=None):
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "training_info.json").read_text(encoding="utf-8"))
    if not info.get("complete"):
        raise ValueError("Training is incomplete; evaluation plots require completed results")
    rows = read_csv(run_dir / "confusion_matrix.csv")
    ids = [int(row["true_class_id"]) for row in rows]
    if not ids:
        raise ValueError("Confusion matrix is empty")
    labels = [f"{code}: {row['true_class_name']}" for code, row in zip(ids, rows)]
    matrix = np.array([[int(row[f"pred_{code}"]) for code in ids] for row in rows])
    support = matrix.sum(axis=1)
    fraction = np.divide(matrix, support[:, None], out=np.zeros_like(matrix, dtype=float), where=support[:, None] != 0)
    report = info["metrics"]["classification_report"]
    # sklearn report keys have no space after the colon.
    class_metrics = [report[f"{code}:{row['true_class_name']}"] for code, row in zip(ids, rows)]
    tuning = read_csv(run_dir / "tuning_results.csv")

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    installed = {font.name for font in font_manager.fontManager.ttflist}
    japanese = next((name for name in ("Yu Gothic", "Meiryo", "Noto Sans CJK JP", "IPAexGothic", "MS Gothic") if name in installed), None)
    font = japanese or "DejaVu Sans"
    if japanese is None and any(any(ord(char) > 127 for char in label) for label in labels):
        print("Japanese font not found: install Noto Sans CJK JP to display Japanese class names.", flush=True)
    out = Path(out) if out else run_dir / "evaluation_plots"
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    with plt.rc_context({"font.family": font, "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"}):
        def save(fig, name):
            try:
                for extension in ("png", "svg"):
                    path = out / f"{name}.{extension}"
                    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
                    outputs.append(str(path.resolve()))
            finally:
                plt.close(fig)

        size = max(6, len(ids) * .58 + 2)
        for name, values, title, color_label in (
            ("confusion_counts", matrix, "Held-out test: confusion matrix (pixels)", "Sample pixels"),
            ("confusion_normalized", fraction, "Held-out test: confusion matrix (row normalized)", "Fraction within true class"),
        ):
            fig, ax = plt.subplots(figsize=(size, size * .88), layout="constrained")
            heat = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if name.endswith("normalized") else None)
            fig.colorbar(heat, ax=ax, shrink=.8, label=color_label)
            ax.set(xticks=range(len(ids)), yticks=range(len(ids)), xticklabels=labels, yticklabels=labels,
                   xlabel="Predicted class", ylabel="True class", title=title)
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            if len(ids) <= 25:
                for i in range(len(ids)):
                    for j in range(len(ids)):
                        text = f"{values[i, j]:.1%}" if name.endswith("normalized") else str(values[i, j])
                        ax.text(j, i, text, ha="center", va="center", fontsize=8,
                                color="white" if values[i, j] > values.max() * .55 else "black")
            save(fig, name)

        fig, ax = plt.subplots(figsize=(max(8, len(ids) * .8), 5), layout="constrained")
        positions = np.arange(len(ids))
        for offset, key, color in ((-1, "precision", "#4477AA"), (0, "recall", "#EEAA33"), (1, "f1-score", "#228833")):
            ax.bar(positions + offset * .25, [item[key] for item in class_metrics], .25, label=key, color=color)
        metrics = info["metrics"]
        ax.set(xticks=positions, xticklabels=[f"{label}\n(n={count:,})" for label, count in zip(labels, support)],
               ylim=(0, 1.08), ylabel="Score", title=f"Held-out test: class scores\nAccuracy={metrics['accuracy']:.3f} | Macro F1={metrics['macro_f1']:.3f}")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
        ax.grid(axis="y", alpha=.2)
        fig.supxlabel("Class-capped samples; scores are not area weighted", fontsize=9)
        save(fig, "class_scores")

        if tuning:
            # CSV is already ranked; std is variability across folds, not a confidence interval.
            means = np.array([float(row["mean_cv_macro_f1"]) for row in tuning])
            stds = np.array([float(row["std_cv_macro_f1"]) for row in tuning])
            fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
            ax.errorbar(np.arange(1, len(tuning) + 1), means, yerr=stds, fmt="o", capsize=3, color="#4477AA")
            ax.set(xlabel="Candidate position (best score first)", ylabel="CV macro F1",
                   title="Spatial cross-validation: parameter candidates\nError bars = fold standard deviation", ylim=(min(-.05, float((means-stds).min())-.03), max(1.05, float((means+stds).max())+.03)))
            ax.grid(alpha=.2)
            save(fig, "tuning_scores")

        importance = run_dir / "feature_importance.csv"
        if info["algorithm"] in ("rf", "lightgbm") and importance.exists():
            items = sorted(read_csv(importance), key=lambda row: float(row["importance"]), reverse=True)[:30][::-1]
            fig, ax = plt.subplots(figsize=(9, max(4, len(items) * .28 + 1.5)), layout="constrained")
            ax.barh([item["feature"] for item in items], [float(item["importance"]) for item in items], color="#4477AA")
            ax.set(xlabel="Impurity importance" if info["algorithm"] == "rf" else "Split count",
                   title="Model feature importance (top 30)\nCorrelated features can share importance; not a causal effect")
            save(fig, "feature_importance")
    (out / "plot_info.json").write_text(json.dumps({"algorithm": info["algorithm"], "source": str(run_dir.resolve()),
        "font": font, "files": outputs, "note": "Test scores measure agreement with teacher labels on class-capped spatial holdout samples. CV error bars are fold standard deviations."}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Evaluation plots saved: {out}", flush=True)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    plot_evaluation(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
