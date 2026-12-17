#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Random Forest Regressor workflow using kNNDM output
Build a continuous wetland suitability model (0-1) using RandomForestRegressor.

Workflow
--------
1. Read train_knndm_with_folds.csv and test_knndm.csv created in R.
2. Use kNNDM folds from the `fold` column through PredefinedSplit.
3. Initial RandomizedSearchCV using ALL candidate predictors.
4. RFECV feature selection using the initial best hyperparameters.
5. Final RandomizedSearchCV using ONLY selected predictors.
6. Train final RandomForestRegressor using selected predictors + final best hyperparameters.
7. Evaluate on the independent kNNDM test set.
8. Save model, metrics, selected features, hyperparameters, feature importance, SHAP and ALE plots.

Important
---------
- No random train/test split is created in Python.
- No random KFold is created in Python.
- All CV steps use the kNNDM folds generated in R.
- The independent kNNDM test set is never used during tuning or feature selection.
"""
import os
import json
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from joblib import dump
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore")

###### Paths
workdir = "/path/to/model_rf/"

knndm_cv_dir = "/path/to/spatial_validation/knndm_outputs_cv"
knndm_split_dir = "/path/to/spatial_validation/knndm_outputs"


train_csv_input = os.path.join(knndm_cv_dir, "train_knndm_with_folds.csv")
test_csv_input = os.path.join(knndm_cv_dir, "test_knndm.csv")

###### Data columns
features = [
    "clay", "sand", "soc", "flow_acc", "flood_rp10",
    "elevation", "slope", "twi",
    "bio1", "bio12", "bio15", "bio17", "bio18", "bio5", "bio6",
    "flow_acc_mean3", "flow_acc_sd3",
    "elevation_mean3", "elevation_sd3",
    "slope_mean3", "slope_sd3",
    "twi_mean3", "twi_sd3"
]
target_col = "label"
fold_col = "fold"

######## General settings
random_state = 42
cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))

######### Workflow switches
# True  = run initial RandomizedSearchCV on all predictors.
# False = load initial_best_hyperparameters_all_features.json.
run_initial_search = True

# True  = run RFECV using initial best hyperparameters.
# False = load selected_features.json.
run_rfecv = True

# Final hyperparameter option after feature selection:
# "search" = run final RandomizedSearchCV using selected predictors.
# "saved"  = load final_best_hyperparameters_selected_features.json.
# "manual" = use manual_final_params below.
final_hyperparameter_option = "search"

######### Search configuration
search_scoring = "neg_root_mean_squared_error"
rfecv_scoring = "neg_root_mean_squared_error"

# Initial search can be smaller to save time because it is only used to provide
# a stronger estimator for RFECV. Final search is the one used for the final model.
n_iter_initial_search = 20
n_iter_final_search = 30

param_dist = {
    "n_estimators": [300, 500, 800, 1200],
    "max_depth": [20, 30, 40, 60, 80],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [2, 4, 8],
    "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
    "bootstrap": [True, False],
}

# Used only when final_hyperparameter_option = "manual".
manual_final_params = {
    "n_estimators": 500,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "bootstrap": True,
}

######### RFECV settings
min_features_to_select = 10
rfecv_step = 1

######### SHAP settings
make_shap = True
shap_sample_size = 3000

######### ALE settings
make_ale = True
ale_max_features = None  # None = ALE plots for all selected features
ale_grid_size = 20
ale_sample_size = 5000

# Display-only de-scaling for ALE x-axis.
# The MODEL is always fed the scaled values (unchanged); we only multiply the
# x-axis tick positions by these factors so the plots show real-world units.
# real_value = scaled_value * factor. Features not listed are plotted as-is.
ale_descale_factors = {
    "clay": 10.0,
    "sand": 10.0,
    "soc": 1.0,
    "flow_acc": 100.0,
    "flood_rp10": 0.01,
    "elevation": 0.01,
    "slope": 0.01,
    "twi": 0.01,
}

# Display-only de-scaling for ALE x-axis.
# The model still uses the original values.
ale_axis_labels = {
    "clay": "Clay mean [0–30 cm] (g/kg)",
    "sand": "Sand mean 0–30 cm] (g/kg)",
    "soc": "SOC mean [0–30 cm] (dg/kg)",
    "flow_acc": "Flow accumulation (km²)",
    "flood_rp10": "RP10 flood depth (m)",
    "elevation": "Elevation (m)",
    "slope": "Slope (degree)",
    "twi": "Topographic wetness index",

    "bio1": "Annual mean temperature (°C)",
    "bio5": "Max temperature of warmest month (°C)",
    "bio6": "Min temperature of coldest month (°C)",

    "bio12": "Annual precipitation (mm)",
    "bio15": "Precipitation seasonality (CV, %)",
    "bio17": "Precipitation of driest quarter (mm)",
    "bio18": "Precipitation of warmest quarter (mm)",
}

######### Output paths
os.makedirs(workdir, exist_ok=True)

out_model = os.path.join(workdir, "rf_final_model.joblib")
out_selected_json = os.path.join(workdir, "selected_features.json")

out_initial_params_json = os.path.join(workdir, "initial_best_hyperparameters_all_features.json")
out_initial_search_csv = os.path.join(workdir, "initial_random_search_cv_results_all_features.csv")

out_final_params_json = os.path.join(workdir, "final_best_hyperparameters_selected_features.json")
out_final_search_csv = os.path.join(workdir, "final_random_search_cv_results_selected_features.csv")

out_report_txt = os.path.join(workdir, "model_report.txt")
out_meta_json = os.path.join(workdir, "metadata.json")
out_importance_csv = os.path.join(workdir, "feature_importance.csv")
out_importance_png = os.path.join(workdir, "feature_importance.png")
out_rfecv_png = os.path.join(workdir, "rfecv_performance.png")
out_shap_png = os.path.join(workdir, "shap_summary.png")

out_training_samples = os.path.join(workdir, "training_samples_knndm_folds.csv")
out_test_samples = os.path.join(workdir, "test_samples_knndm.csv")
out_test_predictions = os.path.join(workdir, "test_predictions.csv")

ale_dir = os.path.join(workdir, "ale_plots")
os.makedirs(ale_dir, exist_ok=True)


######### Helper functions
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calc_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def make_rf(params, n_jobs):
    return RandomForestRegressor(
        **params,
        random_state=random_state,
        n_jobs=n_jobs
    )


def run_random_search(X_train, y_train, param_dist, n_iter, cv, out_params_json, out_results_csv, label):
    """Run RandomizedSearchCV and save best parameters + full CV results."""
    print(f"[{now()}] Running {label} RandomizedSearchCV...")
    print(f"[{now()}] n_iter={n_iter}, scoring={search_scoring}")

    # Base estimator: RandomizedSearchCV will sample all RF hyperparameters
    # from param_dist. n_jobs=1 avoids nested parallelism because the search
    # itself uses n_jobs=cpus.
    base_rf = make_rf({}, n_jobs=1)

    search = RandomizedSearchCV(
        estimator=base_rf,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring=search_scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=cpus,
        verbose=1,
        return_train_score=True,
    )

    search.fit(X_train, y_train)

    best_params = search.best_params_
    best_score = float(search.best_score_)

    with open(out_params_json, "w") as f:
        json.dump(best_params, f, indent=2)

    pd.DataFrame(search.cv_results_).to_csv(out_results_csv, index=False)

    print(f"[{now()}] {label} best params:")
    print(best_params)
    print(f"[{now()}] {label} best CV score: {best_score:.6f}")

    return best_params


def plot_rfecv_curve(selector):
    try:
        scores = np.asarray(selector.cv_results_["mean_test_score"])

        # RFECV evaluates one score per grid point. The grid runs from
        # min_features_to_select up to the total number of features in
        # increments of `rfecv_step`, so derive the x-axis from the actual
        # number of scores instead of assuming step == 1.
        n_points = len(scores)
        n_features = min_features_to_select + rfecv_step * np.arange(n_points)

        if rfecv_scoring == "neg_root_mean_squared_error":
            y_values = -scores
            ylabel = "CV RMSE"
        else:
            y_values = scores
            ylabel = f"CV score ({rfecv_scoring})"

        plt.figure(figsize=(7, 5))
        plt.plot(n_features, y_values, marker="o")
        plt.axvline(selector.n_features_, linestyle="--")
        plt.xlabel("Number of selected features")
        plt.ylabel(ylabel)
        plt.title("RFECV performance")
        plt.tight_layout()
        plt.savefig(out_rfecv_png, dpi=250)
        plt.close()
    except Exception as e:
        print(f"[{now()}] RFECV plot skipped: {e}")


def save_feature_importance(model, selected_features):
    imp = pd.DataFrame({
        "feature": selected_features,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    imp.to_csv(out_importance_csv, index=False)

    plt.figure(figsize=(8, max(5, 0.35 * len(imp))))
    plt.barh(imp["feature"][::-1], imp["importance"][::-1])
    plt.xlabel("Importance")
    plt.title("Random Forest feature importance")
    plt.tight_layout()
    plt.savefig(out_importance_png, dpi=250)
    plt.close()

    return imp

def make_shap_plot(model, X_train_sel, selected_features):
    if not make_shap:
        return None

    try:
        import shap

        print(f"[{now()}] Computing SHAP...")
        rng = np.random.RandomState(random_state)
        n = min(shap_sample_size, len(X_train_sel))
        idx = rng.choice(len(X_train_sel), size=n, replace=False)
        X_shap = X_train_sel.iloc[idx]

        explainer = shap.TreeExplainer(model)
        try:
            shap_values = explainer.shap_values(X_shap, approximate=True)
        except TypeError:
            shap_values = explainer.shap_values(X_shap)

        # For a single-output regressor shap_values is a 2D array. Some SHAP
        # versions wrap it in a list of length 1; unwrap so summary_plot works.
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap.summary_plot(shap_values, X_shap, feature_names=selected_features, show=False)
        plt.tight_layout()
        plt.savefig(out_shap_png, dpi=250, bbox_inches="tight")
        plt.close()
        return out_shap_png

    except Exception as e:
        print(f"[{now()}] SHAP skipped: {e}")
        return None


def compute_ale_1d(model, X, feature, grid_size=20):
    """Simple first-order ALE for one feature.
    Uses positional indexing throughout so it is safe regardless of the
    DataFrame index (train/test splits and subsampling leave a shuffled index).
    """
    x = X[feature].values
    quantiles = np.unique(np.quantile(x, np.linspace(0, 1, grid_size + 1)))

    if len(quantiles) < 3:
        raise ValueError(f"Not enough unique values for ALE: {feature}")

    bin_ids = np.digitize(x, quantiles[1:-1], right=False)
    effects = []
    centers = []
    counts = []

    for k in range(len(quantiles) - 1):
        mask = bin_ids == k
        n_in_bin = int(np.count_nonzero(mask))
        counts.append(n_in_bin)

        if n_in_bin == 0:
            effects.append(0.0)
        else:
            # Positional selection; .loc would assume label==position.
            X_low = X.iloc[mask].copy()
            X_high = X_low.copy()
            X_low[feature] = quantiles[k]
            X_high[feature] = quantiles[k + 1]
            diff = model.predict(X_high) - model.predict(X_low)
            effects.append(float(np.mean(diff)))
        centers.append((quantiles[k] + quantiles[k + 1]) / 2.0)

    ale = np.cumsum(effects)

    # Center the ALE curve on the sample-weighted mean so that the average
    # effect over the data is zero (standard ALE convention).
    counts = np.asarray(counts, dtype=float)
    if counts.sum() > 0:
        ale = ale - np.average(ale, weights=counts)
    else:
        ale = ale - np.mean(ale)
    return np.array(centers), np.array(ale)



def base_feature_name(feature):
    base = feature
    for suffix in ("_mean3", "_sd3"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base

def descale_factor_for(feature):
    """Return the de-scaling factor for a feature's x-axis (display only).
    Focal-window derivatives (e.g. 'slope_mean3', 'slope_sd3') are in the same
    units as their base variable, so they inherit the base factor. Anything not
    covered (including the bio* variables) defaults to 1.0 (no change).
    """
    base = base_feature_name(feature)
    return ale_descale_factors.get(base, 1.0)

def axis_label_for(feature):
    base = base_feature_name(feature)
    label = ale_axis_labels.get(base, feature)
    if feature.endswith("_mean3"):
        return label.replace(")", ", 3×3 mean)") if ")" in label else f"{label} 3×3 mean"
    if feature.endswith("_sd3"):
        return label.replace(")", ", 3×3 SD)") if ")" in label else f"{label} 3×3 SD"
    return label


def make_ale_plots(model, X_train_sel, importance_df):
    if not make_ale:
        return []

    print(f"[{now()}] Computing ALE plots...")
    rng = np.random.RandomState(random_state)
    n = min(ale_sample_size, len(X_train_sel))
    idx = rng.choice(len(X_train_sel), size=n, replace=False)
    X_ale = X_train_sel.iloc[idx].copy()

    if ale_max_features is None:
        top_features = importance_df["feature"].tolist()
    else:
        top_features = importance_df["feature"].head(ale_max_features).tolist()

    paths = []

    for feature in top_features:
        try:
            centers, ale = compute_ale_1d(model, X_ale, feature, grid_size=ale_grid_size)
            out_png = os.path.join(ale_dir, f"ale_{feature}.png")

            # De-scale only the x-axis for display; the model used scaled values.
            factor = descale_factor_for(feature)
            centers_real = centers * factor
            xlabel = axis_label_for(feature)

            plt.figure(figsize=(6, 4))
            plt.plot(centers_real, ale, marker="o")
            plt.axhline(0, linestyle="--", linewidth=1)
            plt.xlabel(xlabel)
            plt.ylabel("ALE effect")
            plt.title(f"ALE plot: {feature}")
            plt.tight_layout()
            plt.savefig(out_png, dpi=250)
            plt.close()
            paths.append(out_png)
        except Exception as e:
            print(f"[{now()}] ALE skipped for {feature}: {e}")

    return paths




def make_predefined_split(train_df):
    """Create a scikit-learn PredefinedSplit from the kNNDM fold column.

    R writes folds as 1, 2, 3, ...; scikit-learn expects 0, 1, 2, ...
    in the test_fold vector.
    """
    if fold_col not in train_df.columns:
        raise ValueError(f"Missing fold column in training data: {fold_col}")

    fold_values = pd.to_numeric(train_df[fold_col], errors="coerce")
    if fold_values.isna().any():
        n_bad = int(fold_values.isna().sum())
        raise ValueError(f"Fold column contains {n_bad} NA/non-numeric values.")

    fold_values = fold_values.astype(int)
    if fold_values.min() < 1:
        raise ValueError("Expected fold values to start at 1, as written by R.")

    test_fold = fold_values.to_numpy() - 1
    cv = PredefinedSplit(test_fold=test_fold)
    return cv, fold_values

######### Main workflow
def main():
    t0 = time.time()

    print(f"[{now()}] Starting RF regressor workflow with kNNDM folds")
    print(f"[{now()}] CPUs: {cpus}")
    print(f"[{now()}] Train input: {train_csv_input}")
    print(f"[{now()}] Test input:  {test_csv_input}")
    print(f"[{now()}] run_initial_search={run_initial_search}")
    print(f"[{now()}] run_rfecv={run_rfecv}")
    print(f"[{now()}] final_hyperparameter_option={final_hyperparameter_option}")

    ######### Load data
    print(f"[{now()}] Step 1/8: Reading kNNDM train/test CSV files...")

    if not os.path.exists(train_csv_input):
        raise FileNotFoundError(f"Training CSV not found: {train_csv_input}")
    if not os.path.exists(test_csv_input):
        raise FileNotFoundError(f"Test CSV not found: {test_csv_input}")

    train_df = pd.read_csv(train_csv_input)
    test_df = pd.read_csv(test_csv_input)

    missing_train = [c for c in features + [target_col, fold_col] if c not in train_df.columns]
    missing_test = [c for c in features + [target_col] if c not in test_df.columns]
    if missing_train:
        raise ValueError(f"Missing columns in training data: {missing_train}")
    if missing_test:
        raise ValueError(f"Missing columns in test data: {missing_test}")

    train_df = train_df[features + [target_col, fold_col]].copy().dropna()
    test_df = test_df[features + [target_col]].copy().dropna()

    if len(train_df) == 0:
        raise ValueError("No training rows left after dropping NaNs.")
    if len(test_df) == 0:
        raise ValueError("No test rows left after dropping NaNs.")

    X_train = train_df[features]
    y_train = train_df[target_col].astype(float)

    X_test = test_df[features]
    y_test = test_df[target_col].astype(float)

    cv, fold_values = make_predefined_split(train_df)
    cv_folds = cv.get_n_splits()

    print(f"[{now()}] Train samples after dropna: {len(train_df)}")
    print(f"[{now()}] Test samples after dropna:  {len(test_df)}")
    print(f"[{now()}] CV: PredefinedSplit from kNNDM folds; n_splits={cv_folds}")
    print(f"[{now()}] Fold counts:")
    print(fold_values.value_counts().sort_index())
    print(f"[{now()}] Train target stats: min={y_train.min():.3f}, max={y_train.max():.3f}, mean={y_train.mean():.3f}")
    print(f"[{now()}] Test target stats:  min={y_test.min():.3f}, max={y_test.max():.3f}, mean={y_test.mean():.3f}")

    ######### Save train/test samples for reproducibility
    train_samples = X_train.copy()
    train_samples[target_col] = y_train
    train_samples[fold_col] = fold_values.to_numpy()

    test_samples = X_test.copy()
    test_samples[target_col] = y_test

    train_samples.to_csv(out_training_samples, index=False)
    test_samples.to_csv(out_test_samples, index=False)

    ######### Initial hyperparameter tuning with all predictors
    print(f"[{now()}] Step 2/8: Initial hyperparameter tuning with all predictors...")

    if run_initial_search:
        initial_best_params = run_random_search(
            X_train=X_train,
            y_train=y_train,
            param_dist=param_dist,
            n_iter=n_iter_initial_search,
            cv=cv,
            out_params_json=out_initial_params_json,
            out_results_csv=out_initial_search_csv,
            label="Initial all-features with kNNDM CV",
        )
    else:
        if not os.path.exists(out_initial_params_json):
            raise FileNotFoundError(
                f"run_initial_search=False, but file does not exist: {out_initial_params_json}. "
                "Run once with run_initial_search=True first."
            )
        with open(out_initial_params_json, "r") as f:
            initial_best_params = json.load(f)
        print(f"[{now()}] Loaded initial best params:")
        print(initial_best_params)

    ######### RFECV feature selection using initial best params
    print(f"[{now()}] Step 3/8: RFECV feature selection with kNNDM CV...")

    rfecv_params = None
    if run_rfecv:
        rfecv_params = initial_best_params.copy()

        # Use the initial best hyperparameters for RFECV,
        # but reduce the number of trees to make feature selection faster.
        rfecv_params["n_estimators"] = 300

        print(f"[{now()}] RFECV estimator params:")
        print(rfecv_params)

        rfecv_rf = make_rf(rfecv_params, n_jobs=1)

        selector = RFECV(
            estimator=rfecv_rf,
            step=rfecv_step,
            cv=cv,
            scoring=rfecv_scoring,
            min_features_to_select=min_features_to_select,
            n_jobs=cpus,
            verbose=1,
        )

        selector.fit(X_train, y_train)
        selected_features = X_train.columns[selector.support_].tolist()
        rfecv_n_features = int(selector.n_features_)

        with open(out_selected_json, "w") as f:
            json.dump(selected_features, f, indent=2)
        plot_rfecv_curve(selector)

        print(f"[{now()}] RFECV selected {rfecv_n_features} features:")
        print(selected_features)

    else:
        if not os.path.exists(out_selected_json):
            raise FileNotFoundError(
                f"run_rfecv=False, but selected_features.json does not exist: {out_selected_json}. "
                "Run once with run_rfecv=True first."
            )
        with open(out_selected_json, "r") as f:
            selected_features = json.load(f)
        rfecv_n_features = len(selected_features)
        print(f"[{now()}] Loaded {rfecv_n_features} selected features:")
        print(selected_features)

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    ######### Final hyperparameter tuning with selected predictors
    print(f"[{now()}] Step 4/8: Final hyperparameter optimization ({final_hyperparameter_option})...")

    if final_hyperparameter_option == "search":
        final_best_params = run_random_search(
            X_train=X_train_sel,
            y_train=y_train,
            param_dist=param_dist,
            n_iter=n_iter_final_search,
            cv=cv,
            out_params_json=out_final_params_json,
            out_results_csv=out_final_search_csv,
            label="Final selected-features with kNNDM CV",
        )
    elif final_hyperparameter_option == "saved":
        if not os.path.exists(out_final_params_json):
            raise FileNotFoundError(
                f"final_hyperparameter_option='saved', but file does not exist: {out_final_params_json}. "
                "Run once with final_hyperparameter_option='search' first."
            )
        with open(out_final_params_json, "r") as f:
            final_best_params = json.load(f)
        print(f"[{now()}] Loaded final best params:")
        print(final_best_params)
    elif final_hyperparameter_option == "manual":
        final_best_params = manual_final_params
        print(f"[{now()}] Using manual final params:")
        print(final_best_params)
    else:
        raise ValueError("final_hyperparameter_option must be 'search', 'saved', or 'manual'.")

    ######### Final model
    print(f"[{now()}] Step 5/8: Training final model...")
    rf_final = make_rf(final_best_params, n_jobs=cpus)
    rf_final.fit(X_train_sel, y_train)

    ######### Model evaluation
    print(f"[{now()}] Step 6/8: Evaluating model on independent kNNDM test set...")

    # Training
    y_train_pred = rf_final.predict(X_train_sel)
    train_r2 = float(r2_score(y_train, y_train_pred))
    train_rmse = calc_rmse(y_train, y_train_pred)
    train_mae = float(mean_absolute_error(y_train, y_train_pred))

    # Test
    y_test_pred = rf_final.predict(X_test_sel)
    test_r2 = float(r2_score(y_test, y_test_pred))
    test_rmse = calc_rmse(y_test, y_test_pred)
    test_mae = float(mean_absolute_error(y_test, y_test_pred))

    ######### Save test predictions for threshold selection
    test_predictions = pd.DataFrame({
        "y_true": np.asarray(y_test),
        "y_score": y_test_pred,
    })
    test_predictions.to_csv(out_test_predictions, index=False)

    print(f"[{now()}] Training R2:   {train_r2:.4f}")
    print(f"[{now()}] Training RMSE: {train_rmse:.4f}")
    print(f"[{now()}] Training MAE:  {train_mae:.4f}")

    print(f"[{now()}] Test R2:       {test_r2:.4f}")
    print(f"[{now()}] Test RMSE:     {test_rmse:.4f}")
    print(f"[{now()}] Test MAE:      {test_mae:.4f}")

    dump(rf_final, out_model)

    ######### Interpretation outputs
    print(f"[{now()}] Step 7/8: Saving interpretation outputs...")
    importance_df = save_feature_importance(rf_final, selected_features)
    shap_path = make_shap_plot(rf_final, X_train_sel, selected_features)
    ale_paths = make_ale_plots(rf_final, X_train_sel, importance_df)

    ######### Report and metadata
    print(f"[{now()}] Step 8/8: Writing report and metadata...")

    with open(out_report_txt, "w") as f:
        f.write("RF Regressor report - kNNDM spatial CV\n\n")
        f.write(f"Date: {datetime.now()}\n")
        f.write(f"Training input: {train_csv_input}\n")
        f.write(f"Test input: {test_csv_input}\n")
        f.write(f"Target column: {target_col}\n")
        f.write(f"Fold column: {fold_col}\n\n")

        f.write("Samples\n")
        f.write("-------\n")
        f.write(f"Training after dropna: {len(train_df)}\n")
        f.write(f"Testing after dropna: {len(test_df)}\n\n")

        f.write("Cross-validation\n")
        f.write("----------------\n")
        f.write(f"PredefinedSplit using kNNDM fold column; n_splits={cv_folds}\n")
        f.write("Same predefined spatial CV object used for initial tuning, RFECV, and final tuning.\n")
        f.write("The independent kNNDM test set was not used during tuning or feature selection.\n\n")

        f.write("Workflow\n")
        f.write("--------\n")
        f.write("1. Initial RandomizedSearchCV with all predictors using kNNDM folds.\n")
        f.write("2. RFECV using initial best hyperparameters and kNNDM folds.\n")
        f.write("3. Final RandomizedSearchCV using selected predictors and kNNDM folds.\n")
        f.write("4. Final model trained with selected predictors and final best hyperparameters.\n")
        f.write("5. Final evaluation on independent kNNDM test set.\n\n")

        f.write("Selected features\n")
        f.write("-----------------\n")
        f.write(f"Number selected: {rfecv_n_features}\n")
        f.write(f"File: {out_selected_json}\n\n")

        f.write("Final hyperparameters\n")
        f.write("---------------------\n")
        for k, v in final_best_params.items():
            f.write(f"{k}: {v}\n")
        f.write("\n")

        f.write("Final model performance\n")
        f.write("-----------------------\n\n")
        f.write("Training:\n")
        f.write(f"R2:   {train_r2:.6f}\n")
        f.write(f"RMSE: {train_rmse:.6f}\n")
        f.write(f"MAE:  {train_mae:.6f}\n\n")
        f.write("Test:\n")
        f.write(f"R2:   {test_r2:.6f}\n")
        f.write(f"RMSE: {test_rmse:.6f}\n")
        f.write(f"MAE:  {test_mae:.6f}\n\n")

    meta = {
        "train_csv_input": train_csv_input,
        "test_csv_input": test_csv_input,
        "knndm_cv_dir": knndm_cv_dir,
        "knndm_split_dir": knndm_split_dir,
        "workdir": workdir,
        "target_col": target_col,
        "fold_col": fold_col,
        "candidate_features": features,
        "selected_features": selected_features,
        "n_selected_features": len(selected_features),
        "random_state": random_state,
        "cv": {
            "method": "PredefinedSplit",
            "source": "kNNDM folds from R",
            "n_splits": cv_folds,
            "fold_counts": {str(k): int(v) for k, v in fold_values.value_counts().sort_index().items()},
        },
        "pipeline": {
            "version": "3.0-kNNDM",
            "workflow": "RandomizedSearchCV -> RFECV -> RandomizedSearchCV -> Random Forest",
        },
        "workflow_switches": {
            "run_initial_search": run_initial_search,
            "run_rfecv": run_rfecv,
            "final_hyperparameter_option": final_hyperparameter_option,
        },
        "initial_search": {
            "n_iter": n_iter_initial_search if run_initial_search else None,
            "scoring": search_scoring,
            "param_dist": param_dist if run_initial_search else None,
            "best_params": initial_best_params,
        },
        "rfecv": {
            "scoring": rfecv_scoring,
            "min_features_to_select": min_features_to_select,
            "step": rfecv_step,
            "estimator_params": rfecv_params if run_rfecv else None,
        },
        "final_search": {
            "option": final_hyperparameter_option,
            "n_iter": n_iter_final_search if final_hyperparameter_option == "search" else None,
            "scoring": search_scoring if final_hyperparameter_option == "search" else None,
            "param_dist": param_dist if final_hyperparameter_option == "search" else None,
            "manual_final_params": manual_final_params if final_hyperparameter_option == "manual" else None,
            "best_params": final_best_params,
        },
        "metrics": {
            "training": {
                "r2": train_r2,
                "rmse": train_rmse,
                "mae": train_mae,
            },
            "test": {
                "r2": test_r2,
                "rmse": test_rmse,
                "mae": test_mae,
            },
        },
        "outputs": {
            "model": out_model,
            "selected_features": out_selected_json,
            "test_predictions": out_test_predictions,
            "feature_importance": out_importance_csv,
            "shap_plot": shap_path,
            "ale_plots": ale_paths,
        },
    }

    with open(out_meta_json, "w") as f:
        json.dump(meta, f, indent=2)

    total_min = (time.time() - t0) / 60.0
    print(f"[{now()}] Done. Runtime: {total_min:.2f} minutes")
    print(f"[{now()}] Outputs saved in: {workdir}")

if __name__ == "__main__":
    main()
