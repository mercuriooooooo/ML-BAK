import base64
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    Ridge,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from ml_core import (
    CV_FOLDS,
    _cross_validate_model,
    _feature_outlier_stats,
    _hard_outlier_mask,
    bayesian_bias_update,
    mape_percent,
    build_anomalies_scatter_image,
    build_boxplots_image,
    build_model_plot_and_data,
    cleaned_paths,
)

BACKEND_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = BACKEND_DIR / "examples"
SOURCE_DIR = Path(os.getenv("ML_BAK_SOURCE_DIR", r"D:\projects\ML_BAK_local\просмотр данных"))
LAB_FILE = SOURCE_DIR / "Benz_LAB_FBP.xls"
SENS_FILE = SOURCE_DIR / "Output_C200_10MIN_20261110.xlsx"
CACHE_CSV = EXAMPLES_DIR / "fs_tkk_joined.csv"
META_JSON = EXAMPLES_DIR / "fs_tkk_meta.json"
PREP_JSON = BACKEND_DIR / "temp_example_preparation.json"

TARGET = "FS_Tkk"
TARGET_LABEL = "ФС Ткк"
CORR_THRESHOLD = 0.90
TOP_K = 10
LAG_STEPS = 0  # шаг = 10 мин; поставьте 3 для лага 30 мин (и удалите кэш в examples/)


def _build_joined_frame():
    lab_raw = pd.read_excel(LAB_FILE, sheet_name="Данные", engine="xlrd")
    lab = lab_raw.iloc[2:].copy()
    lab.columns = ["datetime", "FS_90", "FS_95", TARGET]
    lab["dt"] = pd.to_datetime(lab["datetime"], format="%d.%m.%Y %H:%M:%S", errors="coerce")
    lab[TARGET] = pd.to_numeric(lab[TARGET], errors="coerce")

    lab_rows_raw = int(len(lab))
    lab_valid = lab.dropna(subset=["dt", TARGET])
    lab_clean = (
        lab_valid.groupby("dt", as_index=False)[[TARGET]]
        .mean()
        .sort_values("dt")
        .reset_index(drop=True)
    )

    sens = pd.read_excel(SENS_FILE, sheet_name="C200 - S", engine="openpyxl")
    sensor_rows = int(len(sens))
    sens["dt"] = pd.to_datetime(sens["Date"])
    sens = sens.drop(columns=["Date", "Time"]).sort_values("dt").set_index("dt")
    sensor_columns = int(sens.shape[1])
    constant_cols = sens.columns[sens.std() < 1e-6].tolist()
    sens = sens.drop(columns=constant_cols)

    if LAG_STEPS > 0:
        sens = sens.shift(LAG_STEPS).dropna()

    frame = (
        lab_clean.merge(sens.reset_index(), on="dt", how="inner")
        .sort_values("dt")
        .reset_index(drop=True)
    )
    meta = {
        "lab_rows_raw": lab_rows_raw,
        "lab_rows_valid": int(len(lab_valid)),
        "lab_rows_agg": int(len(lab_clean)),
        "sensor_rows": sensor_rows,
        "sensor_columns": sensor_columns,
        "constant_removed": constant_cols,
        "lag_minutes": int(LAG_STEPS * 10),
        "joined_rows": int(len(frame)),
        "features_before": int(frame.shape[1] - 2),
    }
    return frame, meta


def load_joined_frame():
    if CACHE_CSV.exists() and META_JSON.exists():
        frame = pd.read_csv(CACHE_CSV, parse_dates=["dt"])
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))
        return frame, meta

    if not LAB_FILE.exists() or not SENS_FILE.exists():
        raise FileNotFoundError(
            "Не найдены файлы примера: Benz_LAB_FBP.xls и Output_C200_10MIN_20261110.xlsx"
        )

    frame, meta = _build_joined_frame()
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CACHE_CSV, index=False)
    META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return frame, meta


def select_features(X_train, y_train, corr_thresh=CORR_THRESHOLD, top_k=TOP_K):
    valid_cols = X_train.columns[X_train.std() > 1e-6]
    X_valid = X_train[valid_cols]
    target = pd.Series(np.asarray(y_train, dtype=float), index=X_valid.index)
    target_corr = X_valid.corrwith(target).dropna()
    order = target_corr.abs().sort_values(ascending=False).index
    corr_matrix = X_valid[order].corr().abs()

    selected = []
    for col in order:
        if all(corr_matrix.loc[col, kept] <= corr_thresh for kept in selected):
            selected.append(col)
        if len(selected) >= top_k:
            break
    return selected, target_corr


def _preparation(meta, selected, target_corr, split_idx, split_dt):
    constant_names = ", ".join(meta["constant_removed"]) or "нет"
    lag_min = int(meta.get("lag_minutes", 0))
    lag_note = (
        f"со сдвигом телеметрии назад на {lag_min} мин"
        if lag_min > 0
        else "по точному времени, без усреднения телеметрии в окно"
    )
    features = [
        {"name": name, "corr": round(float(target_corr[name]), 3)}
        for name in selected
    ]
    steps = [
        (
            f"Лаборатория Benz_LAB_FBP.xls, лист «Данные». Цель — {TARGET_LABEL}. "
            f"Служебные строки шапки отброшены ({meta['lab_rows_raw']} записей), "
            f"пустые отметки удалены ({meta['lab_rows_valid']}). "
            f"Повторные анализы одного времени усреднены: осталось {meta['lab_rows_agg']} точек."
        ),
        (
            f"Телеметрия Output_C200_10MIN_20261110.xlsx, лист «C200 - S»: "
            f"{meta['sensor_rows']} строк с шагом 10 минут и {meta['sensor_columns']} датчиков. "
            f"Константные датчики удалены ({len(meta['constant_removed'])}): {constant_names}."
        ),
        (
            f"Стыковка — внутреннее соединение {lag_note}. "
            f"Осталось {meta['joined_rows']} строк, где есть и {TARGET_LABEL}, и показания датчиков."
        ),
        (
            f"Деление хронологическое, 80/20, без перемешивания: "
            f"train {split_idx} строк до {split_dt}, test {meta['joined_rows'] - split_idx} строк начиная с {split_dt}."
        ),
        (
            f"Признаковое пространство сокращено с {meta['features_before']} датчиков до {len(selected)}. "
            f"На train признаки упорядочены по |корреляции Пирсона| с {TARGET_LABEL}. "
            f"Жадный отбор оставляет признак, только если его |r| с уже взятыми не выше {CORR_THRESHOLD:.2f}."
        ),
    ]
    return {
        "target": TARGET,
        "target_label": TARGET_LABEL,
        "corr_threshold": CORR_THRESHOLD,
        "train_rows": int(split_idx),
        "test_rows": int(meta["joined_rows"] - split_idx),
        "split_date": split_dt,
        "features_before": int(meta["features_before"]),
        "features_after": len(selected),
        "selected_features": features,
        "steps": steps,
    }


def _ready_paths():
    return (
        BACKEND_DIR / "temp_example_train_ready.csv",
        BACKEND_DIR / "temp_example_test_ready.csv",
    )


def prepare_example():
    frame, meta = load_joined_frame()
    if len(frame) < 10:
        raise ValueError("После стыковки слишком мало строк для примера.")

    split_idx = int(len(frame) * 0.8)
    train_df = frame.iloc[:split_idx].copy()
    test_df = frame.iloc[split_idx:].copy()
    feature_cols = [col for col in frame.columns if col not in ("dt", TARGET)]
    selected, target_corr = select_features(train_df[feature_cols], train_df[TARGET])
    if not selected:
        raise ValueError("Не удалось отобрать признаки.")

    keep = ["dt", TARGET, *selected]
    train_ready = train_df[keep]
    test_ready = test_df[keep]
    train_path, test_path = _ready_paths()
    train_ready.to_csv(train_path, index=False)
    test_ready.to_csv(test_path, index=False)

    split_dt = pd.Timestamp(test_df["dt"].iloc[0]).strftime("%Y-%m-%d %H:%M")
    preparation = _preparation(meta, selected, target_corr, split_idx, split_dt)
    PREP_JSON.write_text(json.dumps(preparation, ensure_ascii=False, indent=2), encoding="utf-8")

    boxplots_image = build_boxplots_image(train_ready[selected])
    return {
        "task": "example",
        "train_rows": int(len(train_ready)),
        "test_rows": int(len(test_ready)),
        "boxplots_image": boxplots_image,
        "features": _feature_outlier_stats(train_ready[selected]),
        "preparation": preparation,
    }


def _forecast_image(
    model_name,
    train_dt,
    y_train,
    y_train_pred,
    test_dt,
    y_test,
    y_test_pred,
    boundary,
    correlations,
    test_rmse,
    test_r2,
):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.65, 1]})
    ax = axes[0]
    ax.plot(train_dt, y_train, color="#1a365d", marker="o", markersize=3.5, linewidth=1.2, label="Факт (Train)")
    ax.plot(test_dt, y_test, color="#dc2626", marker="o", markersize=3.5, linewidth=1.2, label="Факт (Test)")
    ax.plot(train_dt, y_train_pred, color="#7eb6d9", linestyle="--", marker="o", markersize=3, linewidth=1.2, label=f"Прогноз Train ({model_name})")
    ax.plot(test_dt, y_test_pred, color="#16a34a", linestyle="--", marker="o", markersize=3, linewidth=1.2, label=f"Прогноз Test ({model_name})")
    ax.axvline(boundary, color="#4b5563", linestyle=":", linewidth=1.2, label="Граница Train / Test")
    ax.set_title(f"Прогноз {TARGET_LABEL}: {model_name} (Test RMSE={test_rmse:.2f} °C, R²={test_r2:.2f})")
    ax.set_xlabel("Дата")
    ax.set_ylabel(f"{TARGET_LABEL}, °C")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.grid(True, linestyle="-", alpha=0.45, color="#d3d3d3")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8)
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_ha("right")

    names = [item["name"] for item in correlations][::-1]
    values = [item["corr"] for item in correlations][::-1]
    limit = max(0.8, max(abs(value) for value in values) + 0.05)
    axes[1].barh(names, values, color="#3b6ea5", height=0.7)
    axes[1].axvline(0, color="#111827", linewidth=0.8)
    axes[1].set_xlim(-limit, limit)
    axes[1].set_xlabel("Корреляция r")
    axes[1].set_title(f"Топ-{len(correlations)} неколлинеарных признаков на Train\n(корреляция Пирсона с {TARGET_LABEL})")
    axes[1].grid(True, axis="x", linestyle="-", alpha=0.45, color="#d3d3d3")
    axes[1].set_axisbelow(True)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def finish_example(outlier_features):
    train_path, test_path = _ready_paths()
    if not train_path.exists() or not test_path.exists() or not PREP_JSON.exists():
        raise FileNotFoundError("Сначала запустите обработку примера и дождитесь ящиков с усами.")

    preparation = json.loads(PREP_JSON.read_text(encoding="utf-8"))
    train_df = pd.read_csv(train_path, parse_dates=["dt"])
    test_df = pd.read_csv(test_path, parse_dates=["dt"])

    X_train_clean = train_df.drop(columns=["dt", TARGET])
    y_train_clean = train_df[TARGET]
    dates_train = train_df["dt"]
    X_test = test_df.drop(columns=["dt", TARGET])
    y_test = test_df[TARGET]
    dates_test = test_df["dt"]

    selected = [col for col in (outlier_features or []) if col in X_train_clean.columns]
    hard_mask = _hard_outlier_mask(X_train_clean, selected)
    hard_count = int(hard_mask.sum())
    X_after_hard = X_train_clean[~hard_mask].copy()
    y_after_hard = y_train_clean[~hard_mask].copy()

    if len(X_after_hard) < 5:
        raise ValueError("После жесткой очистки выбросов осталось слишком мало строк для обучения.")

    scaler_anomaly = StandardScaler()
    X_scaled = scaler_anomaly.fit_transform(X_after_hard)
    n_samples = len(X_after_hard)
    n_neighbors = max(2, min(20, n_samples - 1))
    min_samples = max(3, min(15, n_samples // 4))

    anomaly_if = IsolationForest(contamination=0.03, random_state=42).fit_predict(X_scaled) == -1
    anomaly_lof = LocalOutlierFactor(contamination=0.03, n_neighbors=n_neighbors).fit_predict(X_scaled) == -1
    anomaly_dbscan = DBSCAN(eps=2.5, min_samples=min_samples).fit_predict(X_scaled) == -1
    votes = anomaly_if.astype(int) + anomaly_lof.astype(int) + anomaly_dbscan.astype(int)
    ensemble_mask = votes >= 2
    ensemble_count = int(ensemble_mask.sum())
    anomalies_image = build_anomalies_scatter_image(X_scaled, ensemble_mask)

    X_train = X_after_hard[~ensemble_mask].copy()
    y_train = y_after_hard[~ensemble_mask].copy()
    X_test = X_test[X_train.columns]
    boxplots_image = build_boxplots_image(X_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    stacking_cv = max(2, min(5, len(X_train)))
    models = {
        "Bayesian Regression": BayesianRidge(fit_intercept=True, compute_score=True),
        "Huber Regressor": HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000),
        "Ridge Regressor": Ridge(alpha=10.0),
        "Lasso Regressor": Lasso(alpha=0.3, random_state=42),
        "ElasticNet": ElasticNet(alpha=0.5, l1_ratio=0.3, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42
        ),
        "Bagging Regressor": BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42),
            n_estimators=50,
            random_state=42,
        ),
        "Bagging (Huber)": BaggingRegressor(
            estimator=HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000),
            n_estimators=30,
            max_samples=0.85,
            random_state=42,
        ),
        "Voting Ensemble": VotingRegressor([
            ("bayes", BayesianRidge(fit_intercept=True)),
            ("ridge", Ridge(alpha=10.0)),
            ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
        ]),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=120, max_depth=3, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=80, learning_rate=0.05, max_depth=2, min_samples_leaf=5, random_state=42
        ),
        "Stacking Ensemble": StackingRegressor(
            estimators=[
                ("ridge", Ridge(alpha=10.0)),
                ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
                ("et", ExtraTreesRegressor(n_estimators=100, max_depth=3, min_samples_leaf=5, random_state=42)),
            ],
            final_estimator=Ridge(alpha=10.0),
            cv=stacking_cv,
        ),
    }

    model_metrics = []
    scatter_data = {}
    best_forecast = None
    best_rmse = float("inf")
    cv_folds = min(CV_FOLDS, len(X_train))

    for name, model in models.items():
        try:
            cv_r2, cv_rmse = _cross_validate_model(model, X_train, y_train)
        except Exception:
            cv_r2, cv_rmse = None, None

        model.fit(X_train_scaled, y_train)
        y_train_pred = np.ravel(model.predict(X_train_scaled))
        y_test_pred = bayesian_bias_update(np.ravel(model.predict(X_test_scaled)), y_test)
        plot_bundle = build_model_plot_and_data(y_train, y_train_pred, y_test, y_test_pred, name)
        scatter_data[name] = plot_bundle["test_scatter"]

        test_r2 = round(float(r2_score(y_test, y_test_pred)), 3)
        test_rmse = round(float(np.sqrt(mean_squared_error(y_test, y_test_pred))), 3)
        model_metrics.append({
            "name": name,
            "train_R2": round(float(r2_score(y_train, y_train_pred)), 3),
            "train_RMSE": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 3),
            "train_MAPE": mape_percent(y_train, y_train_pred),
            "cv_R2": cv_r2,
            "cv_RMSE": cv_rmse,
            "test_R2": test_r2,
            "test_RMSE": test_rmse,
            "test_MAPE": mape_percent(y_test, y_test_pred),
            "plot_image": plot_bundle["plot_image"],
        })
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            best_forecast = (name, y_train_pred, y_test_pred, test_rmse, test_r2)

    paths = cleaned_paths("example")
    X_train.to_csv(paths["X_train"], index=False)
    y_train.to_frame(name=TARGET).to_csv(paths["y_train"], index=False)
    X_test.to_csv(paths["X_test"], index=False)
    y_test.to_frame(name=TARGET).to_csv(paths["y_test"], index=False)

    best_name, y_train_pred, y_test_pred, test_rmse, test_r2 = best_forecast
    last_train = pd.Timestamp(dates_train.iloc[-1])
    first_test = pd.Timestamp(dates_test.iloc[0])
    boundary = last_train + (first_test - last_train) / 2
    forecast_image = _forecast_image(
        best_name,
        dates_train.loc[X_train.index],
        y_train,
        y_train_pred,
        dates_test,
        y_test,
        y_test_pred,
        boundary,
        preparation["selected_features"],
        test_rmse,
        test_r2,
    )

    return {
        "task": "example",
        "best_model": best_name,
        "initial_rows": int(len(X_train_clean)),
        "hard_outliers": hard_count,
        "ensemble_anomalies": ensemble_count,
        "final_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": cv_folds if cv_folds >= 2 else 0,
        "outlier_features": selected,
        "metrics": model_metrics,
        "scatter_data": scatter_data,
        "boxplots_image": boxplots_image,
        "anomalies_scatter_image": anomalies_image,
        "forecast_image": forecast_image,
        "preparation": preparation,
    }