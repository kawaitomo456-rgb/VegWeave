"""Serializable preprocessing, spatial sampling and estimator definitions."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import loguniform


def feature_code_hash():
    digest = hashlib.sha256()
    for name in ("feature_engine.py", "gsi_dem.py"):
        digest.update((Path(__file__).parent/name).read_bytes())
    return digest.hexdigest()


def feature_code_compatible(code, recipe):
    # v5.0-v5.3 use exactly the same RGB/GSI feature implementation. DSM is an
    # additive feature in v5.4; accepting this known hash preserves those models.
    legacy = "94c66b08847e62eebfdfe855e8ff346625cec04207bd7e1703a71e96955546e4"
    return code == feature_code_hash() or (code == legacy and "dsm" not in recipe.get("features", []))


class FeatureTransform(TransformerMixin, BaseEstimator):
    """Fit clipping and scaling inside every CV training fold, never on test pixels."""
    def __init__(self, names, weights, percentiles=(.5, 99.5)):
        self.names, self.weights, self.percentiles = names, weights, percentiles

    def fit(self, X, y=None):
        self.lower_, self.upper_ = np.percentile(X, self.percentiles, axis=0)
        for name in ("hue_cos_s", "hue_sin_s"):
            if name in self.names:
                i = self.names.index(name)
                self.lower_[i], self.upper_[i] = -1, 1
        data = np.clip(X, self.lower_, self.upper_)
        self.scaler_ = StandardScaler().fit(data)
        if "hue_cos_s" in self.names:
            pair = [self.names.index(v) for v in ("hue_cos_s", "hue_sin_s")]
            self.scaler_.scale_[pair] = max(.25, math.sqrt(float(np.mean(self.scaler_.var_[pair]))))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimensions differ from model")
        return self.scaler_.transform(np.clip(X, self.lower_, self.upper_))*np.asarray(self.weights)


class ClassReservoir:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.items = {}

    def update(self, X, y, rows, cols):
        for code in np.unique(y):
            select = y == code
            values, rr, cc = X[select], rows[select], cols[select]
            priorities = self.rng.random(len(values))
            old = self.items.get(int(code))
            if old is not None:
                if len(old[1]) == self.capacity:
                    keep = priorities < old[1].max()
                    values, priorities, rr, cc = values[keep], priorities[keep], rr[keep], cc[keep]
                values = np.concatenate((old[0], values))
                priorities = np.concatenate((old[1], priorities))
                rr, cc = np.concatenate((old[2], rr)), np.concatenate((old[3], cc))
            if len(priorities) > self.capacity:
                keep = np.argpartition(priorities, self.capacity-1)[:self.capacity]
                values, priorities, rr, cc = values[keep], priorities[keep], rr[keep], cc[keep]
            self.items[int(code)] = (values, priorities, rr, cc)

    def arrays(self):
        if not self.items:
            raise ValueError("No labelled pixels have all features valid")
        codes = sorted(self.items)
        return (np.concatenate([self.items[c][0] for c in codes]),
                np.concatenate([np.full(len(self.items[c][1]), c, dtype=np.uint8) for c in codes]),
                np.concatenate([self.items[c][2] for c in codes]),
                np.concatenate([self.items[c][3] for c in codes]))


def spatial_split(y, groups, folds=3, test_fraction=.2, seed=42):
    """Every class must be represented in holdout and every CV train/validation fold."""
    classes = set(np.unique(y))
    if len(classes) < 2:
        raise ValueError("At least two labelled classes are required")
    if len(np.unique(groups)) < folds+1:
        raise ValueError("Too few spatial blocks. Reduce --spatial-block-m or use more training area.")
    for code in classes:
        if len(np.unique(groups[y == code])) < folds+1:
            raise ValueError(f"Class {code} occupies too few spatial blocks for holdout plus {folds}-fold CV. "
                             "Use more independent labelled areas, fewer folds, or a smaller spatial block.")
    splitter = GroupShuffleSplit(n_splits=100, test_size=test_fraction, random_state=seed)
    for dev, test in splitter.split(np.zeros(len(y)), y, groups):
        if set(y[dev]) != classes or set(y[test]) != classes:
            continue
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(cv.split(np.zeros(len(dev)), y[dev], groups[dev]))
        if all(set(y[dev][a]) == classes and set(y[dev][b]) == classes for a, b in splits):
            return dev, test, splits
    raise ValueError("Cannot make spatial train/CV/test splits containing every class. "
                     "Adjust spatial block size/folds or add independent labelled regions.")


def estimator_and_space(algorithm, seed, names, weights, percentiles):
    if algorithm == "rf":
        classifier = RandomForestClassifier(random_state=seed, n_jobs=1)
        space = {"clf__n_estimators": [200, 400, 600], "clf__max_depth": [None, 10, 20, 40],
                 "clf__min_samples_leaf": [1, 2, 5, 10], "clf__max_features": ["sqrt", .5, 1.0],
                 "clf__class_weight": [None, "balanced"]}
    elif algorithm == "svm":
        classifier = SVC(cache_size=512, random_state=seed)
        space = [dict(clf__kernel=["rbf"], clf__C=loguniform(.01, 1000), clf__gamma=loguniform(.0001, 10),
                      clf__class_weight=[None, "balanced"]),
                 dict(clf__kernel=["linear"], clf__C=loguniform(.01, 1000), clf__class_weight=[None, "balanced"])]
    elif algorithm == "lightgbm":
        from lightgbm import LGBMClassifier
        classifier = LGBMClassifier(random_state=seed, n_jobs=1, verbosity=-1, force_col_wise=True)
        space = {"clf__n_estimators": [200, 400, 800], "clf__num_leaves": [7, 15, 31, 63],
                 "clf__max_depth": [-1, 8, 16], "clf__learning_rate": loguniform(.01, .2),
                 "clf__min_child_samples": [5, 10, 20, 50], "clf__colsample_bytree": [.7, .9, 1.0],
                 "clf__subsample": [.8, 1.0], "clf__subsample_freq": [1],
                 "clf__reg_lambda": loguniform(.001, 10), "clf__class_weight": [None, "balanced"]}
    else:
        raise ValueError("algorithm must be rf, svm or lightgbm")
    return Pipeline([("prep", FeatureTransform(names, weights, percentiles)), ("clf", classifier)]), space


def read_classes(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for row in rows:
        code = int(row.get("class_id", row.get("cluster_id", "")))
        name = (row.get("class_name") or "").strip()
        if not 1 <= code <= 255 or not name or code in result:
            raise ValueError("Class mapping needs unique IDs 1..255 and nonblank class_name")
        if any(item["class_name"] == name for item in result.values()):
            raise ValueError("Class names must be unique in class_mapping.csv; merge same-name semantic classes first")
        result[code] = dict(class_name=name, color_hex=row.get("color_hex", ""))
    return result


def recipe_from_config(config):
    required = ("features", "bands", "rgb_max", "image_windows", "terrain_windows", "terrain_resolution",
                "entropy_bins", "edge_threshold", "vari_epsilon", "feature_names", "feature_groups")
    for key in required:
        if key not in config:
            raise ValueError(f"Feature run_info.json lacks {key}; use the original classification run_info.json")
    keys = (*required, "dem_source", "terrain_crs", "clip_percentiles", "weights", "feature_weights", "terrain_max_cells", "tile_limit")
    return {key: config[key] for key in keys if key in config}
