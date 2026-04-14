from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm


def build_lgbm_params(use_gpu: bool) -> dict[str, object]:
    params: dict[str, object] = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 5,
        "num_leaves": 31,
        "min_child_samples": 80,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 3.0,
        "reg_alpha": 0.5,
        "min_split_gain": 0.0,
        "random_state": 2025,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "cpu",
    }
    if use_gpu:
        params.update(
            {
                "device_type": "gpu",
                "gpu_platform_id": 0,
                "gpu_device_id": 0,
            }
        )
    return params


def rolling_train_predict(
    auto_std: pd.DataFrame,
    feature_cols: list[str],
    window_months: int,
    use_gpu: bool,
) -> tuple[pd.DataFrame, list[pd.DataFrame], str]:
    target_col = "EXCESS_RET" if "EXCESS_RET" in auto_std.columns else "RET"
    dates_sorted = np.sort(auto_std["DATE"].unique())
    pred_list: list[pd.DataFrame] = []
    feature_importance_all: list[pd.DataFrame] = []

    for idx in tqdm(range(window_months, len(dates_sorted)), desc="Rolling training"):
        train_start = dates_sorted[idx - window_months]
        train_end = dates_sorted[idx - 1]
        test_month = dates_sorted[idx]

        train = auto_std[(auto_std["DATE"] >= train_start) & (auto_std["DATE"] <= train_end)]
        test = auto_std[auto_std["DATE"] == test_month]

        val_horizon = 12
        cutoff = train["DATE"].max() - pd.offsets.MonthBegin(val_horizon - 1)
        train_split = train[train["DATE"] < cutoff]
        valid_split = train[train["DATE"] >= cutoff]

        model = lgb.LGBMRegressor(**build_lgbm_params(use_gpu))
        model.fit(
            train_split[feature_cols].fillna(0),
            train_split[target_col],
            eval_set=[(valid_split[feature_cols].fillna(0), valid_split[target_col])],
            eval_metric="l2",
        )

        feature_importance_all.append(
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance": model.feature_importances_,
                    "DATE": test_month,
                }
            )
        )

        prediction_cols = ["PERMNO", "DATE", target_col]
        for optional_col in ["RET", "RF", "MKVALT"]:
            if optional_col in test.columns and optional_col not in prediction_cols:
                prediction_cols.append(optional_col)

        test_pred = test[prediction_cols].copy()
        best_iteration = getattr(model, "best_iteration_", None) or None
        test_pred["PRED"] = model.predict(test[feature_cols].fillna(0), num_iteration=best_iteration)
        pred_list.append(test_pred)

    if not pred_list:
        raise ValueError("No out-of-sample predictions were generated. Check the rolling window size and data range.")

    oos = pd.concat(pred_list, axis=0).reset_index(drop=True)
    return oos, feature_importance_all, target_col

