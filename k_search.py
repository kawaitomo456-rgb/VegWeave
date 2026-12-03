"""Compare MiniBatchKMeans/GMM counts in the same weighted feature space."""
import csv
import json
from pathlib import Path
import time

import numpy as np
from sklearn import config_context
from cluster_models import fit_clusterer, model_centers
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples as sample_silhouettes


def evaluate_k(values, k_min, k_max, out, seed=42, repeats=3,
               silhouette_samples=2000, plot_samples=3000, algorithm="kmeans",
               gmm_covariance="diag", gmm_n_init=3, gmm_max_iter=100, gmm_reg_covar=1e-6):
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1 or not np.isfinite(values).all()
            or not 1 <= k_min <= k_max <= 254 or repeats < 1
            or silhouette_samples < 3 or plot_samples < 1 or algorithm not in ("kmeans", "gmm")
            or gmm_covariance not in ("diag", "full") or gmm_n_init < 1 or gmm_max_iter < 1
            or not np.isfinite(gmm_reg_covar) or gmm_reg_covar <= 0):
        raise ValueError("Invalid sample matrix, k range, repeat count or sample limits")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    rng = np.random.default_rng(seed)
    evaluation_indices = np.sort(rng.choice(len(values), min(silhouette_samples, len(values)), replace=False))
    display_indices = np.sort(rng.choice(len(values), min(plot_samples, len(values)), replace=False))
    evaluation = values[evaluation_indices]
    unique = len(np.unique(values, axis=0))
    # One common projection, fitted before any clustering; PCA is for display only.
    pca = PCA(n_components=min(2, values.shape[1]), svd_solver="full").fit(values)
    components = np.zeros((2, values.shape[1]))
    components[:len(pca.components_)] = pca.components_
    variance = np.zeros(2)
    variance[:len(pca.explained_variance_ratio_)] = np.nan_to_num(pca.explained_variance_ratio_, nan=0.)
    def project(data):
        return (data-pca.mean_) @ components.T
    coordinates = project(values[display_indices])
    np.savez_compressed(out/"pca_projection.npz", mean=pca.mean_, components=components,
                        explained_variance_ratio=variance, plot_sample_indices=display_indices,
                        silhouette_sample_indices=evaluation_indices)
    with (out/"pca_samples.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_index", "PC1", "PC2"])
        writer.writerows(zip(display_indices, coordinates[:, 0], coordinates[:, 1]))

    rows, models, files = [], {}, []
    silhouette_rows = []
    center_rows, assignment_rows = [], []
    def save(fig, name):
        try:
            for suffix in ("png", "svg"):
                filename = f"{name}.{suffix}"
                fig.savefig(out/filename, dpi=180, bbox_inches="tight", facecolor="white")
                files.append(filename)
        finally:
            plt.close(fig)

    bounds = np.vstack([coordinates.min(axis=0), coordinates.max(axis=0)])
    # Include projected centers too, so common axes never cut them off.
    for k in range(k_min, k_max + 1):
        print(f"K search: k={k}, {repeats} repeats; fit={len(values):,}, silhouette={len(evaluation):,} samples", flush=True)
        row = dict(k=k, status="", inertia_mean=None, inertia_std=None, inertia_best=None,
                   silhouette_mean=None, silhouette_std=None, silhouette_valid_repeats=0,
                   silhouette_representative=None, representative_seed=None,
                   silhouette_clusters_min=None, silhouette_clusters_max=None, fit_seconds=0.,
                   aic_mean=None, aic_std=None, aic_best=None, bic_mean=None, bic_std=None, bic_best=None,
                   successful_repeats=0, errors="")
        if k > len(values) or k > unique:
            row["status"] = "skipped: fewer samples/distinct vectors than k"
            rows.append(row)
            continue
        inertias, scores, label_counts, aics, bics, errors = [], [], [], [], [], []
        best = None
        best_coefficients = None
        start = time.perf_counter()
        for repeat in range(repeats):
            try:
                model = fit_clusterer(values, k, seed=seed+repeat, algorithm=algorithm,
                    gmm_covariance=gmm_covariance, gmm_n_init=gmm_n_init,
                    gmm_max_iter=gmm_max_iter, gmm_reg_covar=gmm_reg_covar)
            except (ValueError, np.linalg.LinAlgError) as exc:
                if algorithm == "kmeans":
                    raise
                errors.append(str(exc))
                continue
            if algorithm == "gmm":
                aics.append(float(model.aic(values)))
                bics.append(float(model.bic(values)))
                is_best = best is None or bics[-1] < best.bic(values)
            else:
                inertias.append(float(model.inertia_))
                is_best = best is None or model.inertia_ < best.inertia_
            eval_labels = model.predict(evaluation)
            count = len(np.unique(eval_labels))
            label_counts.append(count)
            coefficients = None
            # Require the full fit to contain k nonempty classes; subset may miss rare ones.
            fit_labels = model.predict(values) if algorithm == "gmm" else model.labels_
            if k >= 2 and len(np.unique(fit_labels)) == k and 2 <= count < len(evaluation):
                with config_context(working_memory=64):
                    coefficients = sample_silhouettes(evaluation, eval_labels, metric="euclidean")
                    scores.append(float(np.mean(coefficients)))
            if is_best:
                best = model
                best_coefficients = coefficients
                row["representative_seed"] = seed+repeat
        if best is None:
            row.update(status="skipped: all GMM fits failed", errors="; ".join(errors), fit_seconds=time.perf_counter()-start)
            rows.append(row)
            continue
        row.update(silhouette_valid_repeats=len(scores), successful_repeats=len(label_counts), errors="; ".join(errors),
                   silhouette_clusters_min=min(label_counts), silhouette_clusters_max=max(label_counts),
                   fit_seconds=time.perf_counter()-start)
        if algorithm == "gmm":
            row.update(aic_mean=float(np.mean(aics)), aic_std=float(np.std(aics)), aic_best=float(best.aic(values)),
                bic_mean=float(np.mean(bics)), bic_std=float(np.std(bics)), bic_best=float(best.bic(values)))
        else:
            row.update(inertia_mean=float(np.mean(inertias)), inertia_std=float(np.std(inertias)), inertia_best=float(best.inertia_))
        if scores:
            row.update(silhouette_mean=float(np.mean(scores)), silhouette_std=float(np.std(scores)))
        if best_coefficients is not None:
            row["silhouette_representative"] = float(np.mean(best_coefficients))
            silhouette_rows.extend(zip([k]*len(evaluation_indices), evaluation_indices,
                                        best.predict(evaluation)+1, best_coefficients))
        row["status"] = ("warning: some GMM fits failed" if errors else "k=1: silhouette undefined" if k == 1 else
                         "silhouette unavailable: degenerate labels" if not scores else
                         "warning: some repeats lack a defined silhouette" if len(scores) < repeats else
                         "warning: silhouette subset misses clusters" if min(label_counts) < k else "ok")
        rows.append(row)
        models[k] = best
        projected_centers = project(model_centers(best))
        bounds[0] = np.minimum(bounds[0], projected_centers.min(axis=0))
        bounds[1] = np.maximum(bounds[1], projected_centers.max(axis=0))
        center_rows.extend((k, i+1, *point) for i, point in enumerate(projected_centers))
        display_labels = best.predict(values[display_indices])+1
        assignment_rows.extend(zip([k]*len(display_indices), display_indices, display_labels))
        print(f"  inertia={row['inertia_mean']}; BIC={row['bic_mean']}; silhouette={row['silhouette_mean']}; {row['status']}", flush=True)

    if not models:
        raise ValueError("No candidate model could be fitted. Increase GMM iteration limit or revise k, features and covariance settings.")
    # Draw after all fits so every k uses exactly the same axes, coordinates and sample.
    margins = np.maximum(bounds[1]-bounds[0], 1e-6)*.08
    for k, model in models.items():
        labels = model.predict(values[display_indices])
        projected_centers = project(model_centers(model))
        palette = plt.get_cmap("tab20")(np.linspace(0, 1, k)) if k <= 20 else plt.get_cmap("hsv")(np.linspace(0, 1, k, endpoint=False))
        cmap = ListedColormap(palette)
        norm = BoundaryNorm(np.arange(-.5, k+.5), k)
        def draw_pca(ax):
            points = ax.scatter(coordinates[:, 0], coordinates[:, 1], c=labels, cmap=cmap, norm=norm,
                            s=7, alpha=.5, rasterized=True)
            ax.scatter(projected_centers[:, 0], projected_centers[:, 1], c=range(k), cmap=cmap, norm=norm,
                   s=150, marker="X", edgecolors="black", linewidths=1, label="Projected model centers")
            for index, point in enumerate(projected_centers, 1):
                ax.annotate(str(index), point, xytext=(5, 5), textcoords="offset points", fontsize=9,
                        bbox=dict(facecolor="white", alpha=.8, edgecolor="none", pad=1))
            ax.set(xlim=(bounds[0, 0]-margins[0], bounds[1, 0]+margins[0]),
               ylim=(bounds[0, 1]-margins[1], bounds[1, 1]+margins[1]),
               xlabel=f"PC1 ({variance[0]:.1%} variance)", ylabel=f"PC2 ({variance[1]:.1%} variance)",
               title="Common PCA projection with model centers")
            ax.legend(loc="upper right", fontsize=8)
            return points
        fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
        points = draw_pca(ax)
        fig.suptitle(f"{'GMM' if algorithm == 'gmm' else 'MiniBatchKMeans'} k={k}: clustering uses all {values.shape[1]} features")
        if k <= 25:
            fig.colorbar(points, ax=ax, ticks=range(k), label="Cluster ID").ax.set_yticklabels(range(1, k+1))
        save(fig, f"pca_k_{k:03d}")

    eligible = [row for row in rows if row["silhouette_mean"] is not None and row["silhouette_valid_repeats"] == repeats]
    recommended = max(eligible, key=lambda row: row["silhouette_mean"])["k"] if eligible else None
    valid = [row for row in rows if row["inertia_mean"] is not None]
    if algorithm == "gmm":
        valid = [row for row in rows if row["bic_mean"] is not None]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    if algorithm == "gmm":
        for metric in ("aic", "bic"):
            ax.errorbar([r["k"] for r in valid], [r[metric+"_mean"] for r in valid],
                yerr=[r[metric+"_std"] for r in valid], fmt="o-", capsize=3, label=metric.upper())
        ax.set(xlabel="Number of components", ylabel="Information criterion (lower is better)", title="GMM AIC / BIC (same fit sample)")
        ax.legend()
    else:
        ax.errorbar([r["k"] for r in valid], [r["inertia_mean"] for r in valid],
                         yerr=[r["inertia_std"] for r in valid], fmt="o-", capsize=3)
        ax.set(xlabel="k", ylabel="Within-cluster sum of squared distances", title="Elbow plot (same fit sample)")
    ax.grid(alpha=.2)
    if k_max-k_min <= 25:
        ax.set_xticks(range(k_min, k_max+1))
    fig.supxlabel(f"Error bars: standard deviation over {repeats} random seeds", fontsize=9)
    save(fig, "gmm_information_criteria" if algorithm == "gmm" else "elbow")

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    scored = [row for row in rows if row["silhouette_mean"] is not None]
    ax.errorbar([r["k"] for r in scored], [r["silhouette_mean"] for r in scored],
                     yerr=[r["silhouette_std"] for r in scored], fmt="o-", capsize=3)
    ax.set(xlabel="k", ylabel="Mean silhouette (higher is better)", title="Mean silhouette across k (same evaluation subset)", ylim=(-1, 1))
    if k_min == 1:
        ax.text(.02, .03, "k=1: silhouette is undefined", transform=ax.transAxes, fontsize=9)
    if recommended is not None:
        ax.axvline(recommended, color="tab:red", linestyle="--", label=f"Highest mean: k={recommended}")
        ax.legend()
    ax.grid(alpha=.2)
    if k_max-k_min <= 25:
        ax.set_xticks(range(k_min, k_max+1))
    fig.supxlabel(f"Error bars: standard deviation over {repeats} random seeds; not accuracy against vegetation labels", fontsize=9)
    save(fig, "silhouette_scores")

    with (out/"k_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename, header, data in (("silhouette_samples.csv", ["k", "sample_index", "cluster_id", "silhouette"], silhouette_rows),
                                    ("pca_centers.csv", ["k", "cluster_id", "PC1", "PC2"], center_rows),
                                    ("pca_assignments.csv", ["k", "sample_index", "cluster_id"], assignment_rows)):
        with (out/filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(data)
    complete_fits = [row for row in valid if row["successful_repeats"] == repeats]
    suggested_bic = min(complete_fits, key=lambda row: row["bic_mean"])["k"] if algorithm == "gmm" and complete_fits else None
    info = dict(complete=True, algorithm=algorithm, k_range=[k_min, k_max], repeats=repeats, seed=seed,
                fit_samples=len(values), silhouette_samples=len(evaluation), plot_samples=len(display_indices),
                dimensions=values.shape[1], distinct_vectors=unique,
                suggested_k_by_silhouette=recommended, pca_explained_variance_ratio=variance.tolist(),
                representative_model="Lowest BIC of repeated fits for each k" if algorithm == "gmm" else "Lowest inertia of repeated fits for each k", files=files,
                note="Same clipped, standardized and weighted sample for every k. Scores use original feature dimensions, not PCA. "
                     "Silhouette subset is uniform and may miss rare clusters (see CSV). Suggested k is a guide, not an automatic selection. "
                     "IDs are local to each k; cluster quality is not vegetation-label accuracy.")
    if algorithm == "gmm":
        info.update(suggested_k_by_bic=suggested_bic, covariance_type=gmm_covariance,
            gmm_n_init=gmm_n_init, gmm_max_iter=gmm_max_iter, gmm_reg_covar=gmm_reg_covar)
    (out/"k_search_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return models, info
