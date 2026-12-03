"""Shared estimators for sampled unsupervised classification and k comparison."""
import warnings

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture


def fit_clusterer(values, k, seed=42, algorithm="kmeans", gmm_covariance="diag",
                  gmm_n_init=3, gmm_max_iter=100, gmm_reg_covar=1e-6):
    if algorithm == "kmeans":
        return MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10, batch_size=4096).fit(values)
    if algorithm != "gmm" or gmm_covariance not in ("diag", "full"):
        raise ValueError("Unknown clustering algorithm or GMM covariance type")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = GaussianMixture(n_components=k, covariance_type=gmm_covariance,
            n_init=gmm_n_init, max_iter=gmm_max_iter, reg_covar=gmm_reg_covar,
            random_state=seed, init_params="kmeans").fit(values)
    if not model.converged_:
        raise ValueError("GMM did not converge. Increase --gmm-max-iter, reduce k or use simpler features/covariance.")
    if not np.isfinite(model.means_).all() or not np.isfinite(model.lower_bound_):
        raise ValueError("GMM produced nonfinite parameters. Increase --gmm-reg-covar or revise features.")
    return model


def model_centers(model):
    return model.means_ if isinstance(model, GaussianMixture) else model.cluster_centers_
