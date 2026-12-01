import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestRegressor, BaggingRegressor
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import HuberRegressor, Ridge, Lasso, ElasticNet, BayesianRidge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import math
from sklearn.decomposition import PCA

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


def process_and_train(train_file, test_file):
    to_float = [
        'FBP', 'PIR2113', 'TIR2004', 'TIRC2001', 'FIRC2180', 
        'TIR2009', 'TIRC2008', 'FIRS2183_2', 'FIRC2201_1', 'TIRC2003'
    ]

    train_data = load_and_clean_csv(train_file, to_float)
    test_data = load_and_clean_csv(test_file, to_float)

    if len(train_data) == 0 or len(test_data) == 0:
        raise ValueError(f"Пустая выборка после очистки! Train: {len(train_data)}, Test: {len(test_data)}")

    y_train_clean1 = train_data['FBP']
    X_train_clean = train_data.drop(columns=['FBP'])

    boxplots_image = build_boxplots_image(X_train_clean)

    #поиск жестких статистических выбросов (IQR + Z-score) на train
    numeric_cols = ['PIR2113', 'FIRC2180', 'FIRC2201_1', 'TIRC2003']
    
    Q1 = X_train_clean[numeric_cols].quantile(0.25)
    Q3 = X_train_clean[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    iqr_mask = ((X_train_clean[numeric_cols] < (Q1 - 1.5 * IQR)) | 
                (X_train_clean[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)

    z_scores = np.abs(stats.zscore(X_train_clean[numeric_cols]))
    z_mask = (z_scores > 3).any(axis=1)

    hard_outliers_mask = iqr_mask & z_mask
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

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        
        y_train_pred = model.predict(X_train_scaled)
        y_test_raw = model.predict(X_test_scaled)
        
        y_test_pred = bayesian_bias_update(y_test_raw, y_test)
        
        plot_bundle = build_model_plot_and_data(y_train, y_train_pred, y_test, y_test_pred, name)
        
        # Сохраняем привычный массив точек для каждой модели
        scatter_data[name] = plot_bundle["test_scatter"]
        all_plots_data[name] = plot_bundle
        
        metrics = {
            "name": name,
            "train_R2": round(float(r2_score(y_train, y_train_pred)), 3),
            "train_RMSE": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 3),
            "test_R2": round(float(r2_score(y_test, y_test_pred)), 3),
            "test_RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_test_pred))), 3),
            "plot_image": plot_bundle["plot_image"],
        }
        model_metrics.append(metrics)

    # 7. Сохранение для Optuna
    X_train.to_csv("temp_X_clean.csv", index=False)
    y_train.to_csv("temp_y_clean.csv", index=False)
    X_test.to_csv("temp_X_test.csv", index=False)
    y_test.to_csv("temp_y_test.csv", index=False)

    return {
        "initial_rows": len(train_data),
        "hard_outliers": hard_outliers_count,
        "ensemble_anomalies": ensemble_outliers_count,
        "final_rows": len(X_train),
        "test_rows": len(X_test),
        "metrics": model_metrics,
        "scatter_data": scatter_data,
        "boxplots_image": boxplots_image,
        "anomalies_scatter_image": anomalies_scatter_image
}
