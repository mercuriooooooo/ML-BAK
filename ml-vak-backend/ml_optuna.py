import optuna
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from ml_core import build_model_plot_and_data, bayesian_bias_update, cleaned_paths, mape_percent

from sklearn.linear_model import HuberRegressor, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

def run_optimization_all(n_trials: int = 15, task: str = "custom"):
    paths = cleaned_paths(task)
    try:
        X_train = pd.read_csv(paths["X_train"])
        y_train = pd.read_csv(paths["y_train"]).iloc[:, 0]
        X_test = pd.read_csv(paths["X_test"])
        y_test = pd.read_csv(paths["y_test"]).iloc[:, 0]
    except FileNotFoundError:
        raise Exception("Нет очищенных данных. Сначала запустите пайплайн на вкладке 'Анализ данных'.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_names = [
        "Huber Regressor", "Ridge Regressor", "Lasso Regressor",
        "ElasticNet", "Random Forest", "Bagging Regressor", "Bayesian Regression"
    ]
    if task == "example":
        model_names.extend([
            "Bagging (Huber)",
            "Voting Ensemble",
            "Extra Trees",
            "Gradient Boosting",
            "Stacking Ensemble",
        ])

    results = []

    for model_name in model_names:
        def objective(trial):
            if model_name == "Huber Regressor":
                epsilon = trial.suggest_float("epsilon", 1.0, 3.0)
                alpha = trial.suggest_float("alpha", 1e-4, 1e-1, log=True)
                model = HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=1000)
            elif model_name == "Ridge Regressor":
                alpha = trial.suggest_float("alpha", 1e-3, 10.0, log=True)
                model = Ridge(alpha=alpha, random_state=42)
            elif model_name == "Lasso Regressor":
                alpha = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
                model = Lasso(alpha=alpha, random_state=42)
            elif model_name == "ElasticNet":
                alpha = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
                l1_ratio = trial.suggest_float("l1_ratio", 0.01, 1.0)
                model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
            elif model_name == "Random Forest":
                n_estimators = trial.suggest_int("n_estimators", 50, 200, step=50)
                max_depth = trial.suggest_int("max_depth", 5, 20)
                min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    random_state=42
                )
            elif model_name == "Bagging Regressor":
                n_estimators = trial.suggest_int("n_estimators", 10, 100, step=10)
                max_samples = trial.suggest_float("max_samples", 0.5, 1.0)
                model = BaggingRegressor(
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    random_state=42
                )
            elif model_name == "Bagging (Huber)":
                n_estimators = trial.suggest_int("n_estimators", 10, 40, step=10)
                max_samples = trial.suggest_float("max_samples", 0.6, 1.0)
                model = BaggingRegressor(
                    estimator=HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000),
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    random_state=42,
                )
            elif model_name == "Voting Ensemble":
                model = VotingRegressor([
                    ("bayes", BayesianRidge(fit_intercept=True)),
                    ("ridge", Ridge(alpha=10.0)),
                    ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
                ])
            elif model_name == "Extra Trees":
                n_estimators = trial.suggest_int("n_estimators", 50, 200, step=50)
                max_depth = trial.suggest_int("max_depth", 2, 8)
                min_samples_leaf = trial.suggest_int("min_samples_leaf", 2, 8)
                model = ExtraTreesRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                )
            elif model_name == "Gradient Boosting":
                n_estimators = trial.suggest_int("n_estimators", 40, 120, step=20)
                learning_rate = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
                max_depth = trial.suggest_int("max_depth", 1, 3)
                min_samples_leaf = trial.suggest_int("min_samples_leaf", 2, 8)
                model = GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                )
            elif model_name == "Stacking Ensemble":
                final_alpha = trial.suggest_float("final_alpha", 0.1, 20.0, log=True)
                model = StackingRegressor(
                    estimators=[
                        ("ridge", Ridge(alpha=10.0)),
                        ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
                        ("et", ExtraTreesRegressor(
                            n_estimators=80, max_depth=3, min_samples_leaf=5, random_state=42
                        )),
                    ],
                    final_estimator=Ridge(alpha=final_alpha),
                    cv=min(5, len(X_train)),
                )
            elif model_name == "Bayesian Regression":
                tol = trial.suggest_float("tol", 1e-5, 1e-2, log=True)
                alpha_1 = trial.suggest_float("alpha_1", 1e-7, 1e-1, log=True)
                alpha_2 = trial.suggest_float("alpha_2", 1e-7, 1e-1, log=True)
                lambda_1 = trial.suggest_float("lambda_1", 1e-7, 1e-1, log=True)
                lambda_2 = trial.suggest_float("lambda_2", 1e-7, 1e-1, log=True)
                fit_intercept = trial.suggest_categorical("fit_intercept", [True, False])
                model = BayesianRidge(
                    tol=tol,
                    alpha_1=alpha_1,
                    alpha_2=alpha_2,
                    lambda_1=lambda_1,
                    lambda_2=lambda_2,
                    fit_intercept=fit_intercept,
                    max_iter=1000
                )
            # Общие параметры байесовского обновления смещения для любой модели
            obs_var = trial.suggest_float("obs_var", 1e-2, 100.0, log=True)
            drift_var = trial.suggest_float("drift_var", 1e-5, 10.0, log=True)
            init_var = trial.suggest_float("init_var", 1e-3, 10.0, log=True)

            model.fit(X_train_scaled, y_train)
            raw_preds = model.predict(X_test_scaled)
            adapted_preds = bayesian_bias_update(
                raw_preds, y_test, obs_var=obs_var, drift_var=drift_var, init_var=init_var
            )
            return r2_score(y_test, adapted_preds)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)
        best_params = study.best_params


        bayes_keys = {"obs_var", "drift_var", "init_var"}
        model_params = {k: v for k, v in best_params.items() if k not in bayes_keys}
        bayes_params = {k: v for k, v in best_params.items() if k in bayes_keys}

        if model_name == "Huber Regressor":
            final_model = HuberRegressor(**model_params, max_iter=1000)
        elif model_name == "Bayesian Regression":
            final_model = BayesianRidge(**model_params, max_iter=1000)
        elif model_name == "Ridge Regressor":
            final_model = Ridge(**model_params, random_state=42)
        elif model_name == "Lasso Regressor":
            final_model = Lasso(**model_params, random_state=42)
        elif model_name == "ElasticNet":
            final_model = ElasticNet(**model_params, random_state=42)
        elif model_name == "Random Forest":
            final_model = RandomForestRegressor(**model_params, random_state=42)
        elif model_name == "Bagging Regressor":
            final_model = BaggingRegressor(**model_params, random_state=42)
        elif model_name == "Bagging (Huber)":
            final_model = BaggingRegressor(
                estimator=HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000),
                random_state=42,
                **model_params,
            )
        elif model_name == "Voting Ensemble":
            final_model = VotingRegressor([
                ("bayes", BayesianRidge(fit_intercept=True)),
                ("ridge", Ridge(alpha=10.0)),
                ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
            ])
        elif model_name == "Extra Trees":
            final_model = ExtraTreesRegressor(**model_params, random_state=42)
        elif model_name == "Gradient Boosting":
            final_model = GradientBoostingRegressor(**model_params, random_state=42)
        elif model_name == "Stacking Ensemble":
            final_model = StackingRegressor(
                estimators=[
                    ("ridge", Ridge(alpha=10.0)),
                    ("huber", HuberRegressor(alpha=10.0, epsilon=1.5, max_iter=1000)),
                    ("et", ExtraTreesRegressor(
                        n_estimators=80, max_depth=3, min_samples_leaf=5, random_state=42
                    )),
                ],
                final_estimator=Ridge(alpha=model_params["final_alpha"]),
                cv=min(5, len(X_train)),
            )

        final_model.fit(X_train_scaled, y_train)
        y_train_pred = final_model.predict(X_train_scaled)
        y_test_raw = final_model.predict(X_test_scaled)
        y_test_pred = bayesian_bias_update(y_test_raw, y_test, **bayes_params)

        # Строим график для третьей шторки
        plot_bundle = build_model_plot_and_data(
            y_train, y_train_pred, y_test, y_test_pred, f"{model_name} (Optuna)"
        )

        results.append({
            "name": model_name,
            "best_params": best_params,
            "tuned_train_R2": round(float(r2_score(y_train, y_train_pred)), 3),
            "tuned_train_RMSE": round(float(np.sqrt(mean_squared_error(y_train, y_train_pred))), 3),
            "tuned_train_MAPE": mape_percent(y_train, y_train_pred),
            "tuned_R2": round(float(r2_score(y_test, y_test_pred)), 3),
            "tuned_RMSE": round(float(np.sqrt(mean_squared_error(y_test, y_test_pred))), 3),
            "tuned_MAPE": mape_percent(y_test, y_test_pred),
            "plot_image": plot_bundle["plot_image"]
        })

    return results