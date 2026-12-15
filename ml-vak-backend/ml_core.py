import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestRegressor, BaggingRegressor
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import HuberRegressor, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import math
from sklearn.decomposition import PCA

BACKEND_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = BACKEND_DIR / "examples"
EXAMPLE_TRAIN = EXAMPLES_DIR / "dataTrain_BENZ_FBP.csv"
EXAMPLE_TEST = EXAMPLES_DIR / "dataTest_BENZ_FBP.csv"
CV_FOLDS = 5
TASKS = ("custom", "example")

def build_boxplots_image(df):
    cols = df.columns.tolist()
    n_cols = 3
    n_rows = math.ceil(len(cols) / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, col in enumerate(cols):
        ax = axes[idx]
        ax.boxplot(
            df[col].dropna(),
            patch_artist=True,
            widths=0.7,
            boxprops=dict(facecolor='#f7b6c2', edgecolor='#7f7f7f', linewidth=1),
            whiskerprops=dict(color='#7f7f7f', linewidth=1),
            capprops=dict(color='#7f7f7f', linewidth=1),
            medianprops=dict(color='#7f7f7f', linewidth=1.2),
            flierprops=dict(marker='o', markerfacecolor='none', markeredgecolor='#7f7f7f', markersize=4)
        )
        ax.set_title(f'Boxplot: {col}', fontsize=11)
        ax.set_xticks([])
        ax.grid(True, axis='y', linestyle='-', alpha=0.5, color='#d3d3d3')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_edgecolor('#cccccc')

    for idx in range(len(cols), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def build_anomalies_scatter_image(X_scaled, anomaly_mask):
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(8, 6))
    normal_mask = ~anomaly_mask

    ax.scatter(
        coords[normal_mask, 0],
        coords[normal_mask, 1],
        c='#4c72b0',
        s=35,
        alpha=0.85,
        label='Нормальные данные'
    )
    ax.scatter(
        coords[anomaly_mask, 0],
        coords[anomaly_mask, 1],
        c='red',
        marker='x',
        s=65,
        linewidths=2,
        label='Аномалии (IF+LOF+DBSCAN)'
    )

    ax.set_title('Визуализация ансамблевых аномалий (PCA 2D)', fontsize=12)
    ax.set_xlabel('Компонента 1')
    ax.set_ylabel('Компонента 2')
    ax.grid(True, linestyle='-', alpha=0.5, color='#d3d3d3')
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_edgecolor('#cccccc')
    ax.legend(loc='best', fontsize='small')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

def build_model_plot_and_data(y_train, y_train_pred, y_test, y_test_pred, model_name):
    plt.figure(figsize=(9, 8))

    plt.scatter(y_train, y_train_pred, color='skyblue', alpha=0.3, label='train данные', edgecolor='none')
    plt.scatter(y_test, y_test_pred, color='deepskyblue', alpha=0.1, label='test данные', edgecolor='none')

    all_values = np.concatenate([y_train, y_train_pred, y_test, y_test_pred])
    min_val, max_val = float(all_values.min()), float(all_values.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='greenyellow', linestyle='--', lw=2, label='идеал (y = x)')

    coef_train = np.polyfit(y_train, y_train_pred, 1)
    poly_train = np.poly1d(coef_train)
    plt.plot([min_val, max_val], poly_train([min_val, max_val]), color='blueviolet', 
             label=f'Тренд Train: y = {coef_train[0]:.2f}x + {coef_train[1]:.2f}')

    coef_test = np.polyfit(y_test, y_test_pred, 1)
    poly_test = np.poly1d(coef_test)
    plt.plot([min_val, max_val], poly_test([min_val, max_val]), color='deeppink', 
             label=f'Тренд Test: y = {coef_test[0]:.2f}x + {coef_test[1]:.2f}')
    
    plt.xlabel("истинные значения")
    plt.ylabel("предсказанные значения")
    plt.title(model_name)
    
    plt.legend(loc='upper left', fontsize='small')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120)
    plt.close()
    buf.seek(0)
    plot_base64 = base64.b64encode(buf.read()).decode('utf-8')

    test_points = [
        {"actual": round(float(act), 2), "predicted": round(float(pred), 2)} 
        for act, pred in zip(y_test, y_test_pred)
    ]
    
    train_points = [
        {"actual": round(float(act), 2), "predicted": round(float(pred), 2)} 
        for act, pred in zip(y_train, y_train_pred)
    ]

    return {
        "plot_image": plot_base64,
        "test_scatter": test_points,
        "train_scatter": train_points,
        "trends": {
            "min_val": round(min_val, 2),
            "max_val": round(max_val, 2),
            "train_slope": round(float(coef_train[0]), 4),
            "train_intercept": round(float(coef_train[1]), 4),
            "test_slope": round(float(coef_test[0]), 4),
            "test_intercept": round(float(coef_test[1]), 4),
        }
    }

def mape_percent(y_true, y_pred) -> float:
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    denom = np.maximum(np.abs(actual), 1e-8)
    return round(float(np.mean(np.abs(actual - predicted) / denom) * 100), 2)


def bayesian_bias_update(base_preds, y_true, obs_var: float = 1.0, drift_var: float = 0.05, init_var: float = 1.0):
    base_preds = np.asarray(base_preds, dtype=float)
    y_arr = np.asarray(y_true, dtype=float)
    adapted_preds = np.zeros_like(base_preds, dtype=float)

    bias_mean = 0.0
    bias_var = float(init_var)

    for t in range(len(base_preds)):
        prior_var = bias_var + drift_var
        y_hat = base_preds[t] + bias_mean
        adapted_preds[t] = y_hat

        residual = y_arr[t] - y_hat
        kalman_gain = prior_var / (prior_var + obs_var + 1e-12)
        bias_mean = bias_mean + kalman_gain * residual
        bias_var = (1.0 - kalman_gain) * prior_var

    return adapted_preds

def load_and_clean_csv(filepath, cols):
    df = pd.read_csv(filepath, sep=';', skiprows=[1])
    
    df = df[cols].copy()
    
    for col in cols:
        cleaned = (
            df[col]
            .astype(str)
            .str.replace(',', '.', regex=False)
            .str.replace('\xa0', '', regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(cleaned, errors='coerce')
        
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    return df


def _check_task(task: str) -> str:
    if task not in TASKS:
        raise ValueError("Неизвестная задача")
    return task


def _ready_paths(task: str):
    task = _check_task(task)
    return (
        BACKEND_DIR / f"temp_{task}_train_ready.csv",
        BACKEND_DIR / f"temp_{task}_test_ready.csv",
    )


def cleaned_paths(task: str = "custom"):
    task = _check_task(task)
    return {
        "X_train": BACKEND_DIR / f"temp_{task}_X_clean.csv",
        "y_train": BACKEND_DIR / f"temp_{task}_y_clean.csv",
        "X_test": BACKEND_DIR / f"temp_{task}_X_test.csv",
        "y_test": BACKEND_DIR / f"temp_{task}_y_test.csv",
    }


def _feature_outlier_stats(X: pd.DataFrame):
    stats_rows = []
    for col in X.columns:
        series = X[col]
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_count = int(((series < lower) | (series > upper)).sum())

        z_values = np.abs(stats.zscore(series.to_numpy(dtype=float), nan_policy="omit"))
        z_values = np.nan_to_num(z_values, nan=0.0)
        z_count = int((z_values > 3).sum())
        stats_rows.append({
            "name": col,
            "iqr_outliers": iqr_count,
            "z_outliers": z_count,
        })
    return stats_rows


def _hard_outlier_mask(X: pd.DataFrame, columns):
    columns = [col for col in columns if col in X.columns]
    if not columns:
        return pd.Series(False, index=X.index)

    q1 = X[columns].quantile(0.25)
    q3 = X[columns].quantile(0.75)
    iqr = q3 - q1
    iqr_mask = (
        (X[columns] < (q1 - 1.5 * iqr)) | (X[columns] > (q3 + 1.5 * iqr))
    ).any(axis=1)

    z_values = np.abs(stats.zscore(X[columns].to_numpy(dtype=float), nan_policy="omit"))
    z_values = np.nan_to_num(z_values, nan=0.0)
    if z_values.ndim == 1:
        z_values = z_values.reshape(-1, 1)
    z_mask = pd.Series((z_values > 3).any(axis=1), index=X.index)
    return iqr_mask & z_mask


def _cross_validate_model(model, X, y):
    n_splits = min(CV_FOLDS, len(X))
    if n_splits < 2:
        return None, None

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])
    scores = cross_validate(
        pipe,
        X,
        y,
        cv=KFold(n_splits=n_splits, shuffle=True, random_state=42),
        scoring={"r2": "r2", "rmse": "neg_root_mean_squared_error"},
    )
    return (
        round(float(np.mean(scores["test_r2"])), 3),
        round(float(-np.mean(scores["test_rmse"])), 3),
    )


def prepare_preview(train_file, test_file, task: str = "custom"):
    task = _check_task(task)
    to_float = [
        'FBP', 'PIR2113', 'TIR2004', 'TIRC2001', 'FIRC2180',
        'TIR2009', 'TIRC2008', 'FIRS2183_2', 'FIRC2201_1', 'TIRC2003'
    ]

    train_data = load_and_clean_csv(train_file, to_float)
    test_data = load_and_clean_csv(test_file, to_float)

    if len(train_data) == 0 or len(test_data) == 0:
        raise ValueError(f"Пустая выборка после очистки! Train: {len(train_data)}, Test: {len(test_data)}")

    X_train_clean = train_data.drop(columns=['FBP'])
    boxplots_image = build_boxplots_image(X_train_clean)
    features = _feature_outlier_stats(X_train_clean)

    train_path, test_path = _ready_paths(task)
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    return {
        "task": task,
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "boxplots_image": boxplots_image,
        "features": features,
    }


def prepare_example_preview():
    if not EXAMPLE_TRAIN.exists() or not EXAMPLE_TEST.exists():
        raise FileNotFoundError("Пример данных не найден.")
    return prepare_preview(EXAMPLE_TRAIN, EXAMPLE_TEST, task="example")


def finish_training(outlier_features, task: str = "custom"):
    task = _check_task(task)
    train_path, test_path = _ready_paths(task)
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Сначала запустите обработку данных и дождитесь ящиков с усами.")

    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    y_train_clean1 = train_data['FBP']
    X_train_clean = train_data.drop(columns=['FBP'])
    boxplots_image = build_boxplots_image(X_train_clean)

    selected = [col for col in (outlier_features or []) if col in X_train_clean.columns]
    hard_outliers_mask = _hard_outlier_mask(X_train_clean, selected)
    hard_outliers_count = int(hard_outliers_mask.sum())

    X_train_clean2 = X_train_clean[~hard_outliers_mask].copy()
    y_train_clean2 = y_train_clean1[~hard_outliers_mask].copy()

    #ансамблевый поиск аномалий на train
    scaler_anomaly = StandardScaler()
    X_scaled_for_anomaly = scaler_anomaly.fit_transform(X_train_clean2)

    iso = IsolationForest(contamination=0.03, random_state=42)
    anomaly_if = iso.fit_predict(X_scaled_for_anomaly) == -1

    lof = LocalOutlierFactor(contamination=0.03, n_neighbors=20)
    anomaly_lof = lof.fit_predict(X_scaled_for_anomaly) == -1

    dbscan = DBSCAN(eps=2.5, min_samples=15)
    anomaly_dbscan = dbscan.fit_predict(X_scaled_for_anomaly) == -1

    anomaly_votes = anomaly_if.astype(int) + anomaly_lof.astype(int) + anomaly_dbscan.astype(int)
    ensemble_outliers_mask = anomaly_votes >= 2
    ensemble_outliers_count = int(ensemble_outliers_mask.sum())

    anomalies_scatter_image = build_anomalies_scatter_image(X_scaled_for_anomaly, ensemble_outliers_mask)

    X_train = X_train_clean2[~ensemble_outliers_mask].copy()
    y_train = y_train_clean2[~ensemble_outliers_mask].copy()

    y_test = test_data['FBP']
    X_test = test_data[X_train.columns]

    #маштабирование
    final_scaler = StandardScaler()
    X_train_scaled = final_scaler.fit_transform(X_train)
    X_test_scaled = final_scaler.transform(X_test)

    #обучение и оценка моделей
    models = {
        "Bayesian Regression": BayesianRidge(fit_intercept=True, compute_score=True),
        "Huber Regressor": HuberRegressor(max_iter=1000),
        "Ridge Regressor": Ridge(random_state=42),
        "Lasso Regressor": Lasso(random_state=42),
        "ElasticNet": ElasticNet(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Bagging Regressor": BaggingRegressor(random_state=42)
    }
    
    model_metrics = []
    scatter_data = {}
    all_plots_data = {}

    cv_folds = min(CV_FOLDS, len(X_train))

    for name, model in models.items():
        try:
            cv_r2, cv_rmse = _cross_validate_model(model, X_train, y_train)
        except Exception:
            cv_r2, cv_rmse = None, None

        model.fit(X_train_scaled, y_train)
        
        y_train_pred = model.predict(X_train_scaled)
        y_test_raw = model.predict(X_test_scaled)
        
        y_test_pred = bayesian_bias_update(y_test_raw, y_test)
        
        plot_bundle = build_model_plot_and_data(y_train, y_train_pred, y_test, y_test_pred, name)
        
        scatter_data[name] = plot_bundle["test_scatter"]
        all_plots_data[name] = plot_bundle
        
        metrics = {
            "name": name,
            "train_R2": round(float(r2_score(y_train, y_train_pred)), 3),
            "train_RMSE": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 3),
            "train_MAPE": mape_percent(y_train, y_train_pred),
            "cv_R2": cv_r2,
            "cv_RMSE": cv_rmse,
            "test_R2": round(float(r2_score(y_test, y_test_pred)), 3),
            "test_RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_test_pred))), 3),
            "test_MAPE": mape_percent(y_test, y_test_pred),
            "plot_image": plot_bundle["plot_image"],
        }
        model_metrics.append(metrics)

    paths = cleaned_paths(task)
    X_train.to_csv(paths["X_train"], index=False)
    y_train.to_csv(paths["y_train"], index=False)
    X_test.to_csv(paths["X_test"], index=False)
    y_test.to_csv(paths["y_test"], index=False)

    return {
        "task": task,
        "initial_rows": len(train_data),
        "hard_outliers": hard_outliers_count,
        "ensemble_anomalies": ensemble_outliers_count,
        "final_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_folds": cv_folds if cv_folds >= 2 else 0,
        "outlier_features": selected,
        "metrics": model_metrics,
        "scatter_data": scatter_data,
        "boxplots_image": boxplots_image,
        "anomalies_scatter_image": anomalies_scatter_image
    }
