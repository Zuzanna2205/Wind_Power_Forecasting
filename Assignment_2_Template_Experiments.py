########################################################################################################################
# IMPORTS
# You absolutely need these
# from influxdb import InfluxDBClient   # REMOVED — no longer needed
import mlflow
import optuna
import matplotlib
import joblib

# You will probably need these
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# This are for example purposes. You may discard them if you don't use them.
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
from urllib.parse import urlparse
from xgboost import XGBRegressor

### TODO -> HERE YOU CAN ADD ANY OTHER LIBRARIES YOU MAY NEED ###

########################################################################################################################

## Step 1: The Data (from CSVs)


def read_csv_with_time_index(path):
    """Helper to read CSVs with a datetime index."""
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df

def create_eda_plots(joined_dfs):
    """
    Create exploratory data analysis plots for wind power data
    """
    fig, ax = plt.subplots(1,3, figsize=(25,4))

    # Speed and Power for the last 7 days
    ax[0].plot(joined_dfs["Speed"].tail(int(7*24/3)), label="Speed", color="blue")
    ax[0].plot(joined_dfs["Total"].tail(int(7*24/3)), label="Power", color="tab:red")
    ax[0].set_title("Windspeed & Power Generation over last 7 days")
    ax[0].set_xlabel("Time")
    ax[0].tick_params(axis='x', labelrotation = 45)
    ax[0].set_ylabel("Windspeed [m/s], Power [MW]")
    ax[0].legend()

    # Speed vs Total (Power Curve nature)
    ax[1].scatter(joined_dfs["Speed"], joined_dfs["Total"])
    power_curve = joined_dfs.groupby("Speed").median(numeric_only=True)["Total"]
    ax[1].plot(power_curve.index, power_curve.values, "k:", label="Power Curve")
    ax[1].legend()
    ax[1].set_title("Windspeed vs Power")
    ax[1].set_ylabel("Power [MW]")
    ax[1].set_xlabel("Windspeed [m/s]")

    # Speed and Power per Wind Direction
    if "Direction" in joined_dfs.columns:
        wind_grouped_by_direction = joined_dfs.groupby("Direction").mean(numeric_only=True).reset_index()
        bar_width = 0.5
        x = np.arange(len(wind_grouped_by_direction.index))
        ax[2].bar(x, wind_grouped_by_direction.Total, width=0.5, label="Power", color="tab:red")
        ax[2].bar(x + bar_width, wind_grouped_by_direction.Speed, width=0.5, label="Speed", color="blue")
        ax[2].legend()
        ax[2].set_xticks(x)
        ax[2].set_xticklabels(wind_grouped_by_direction.Direction)
        ax[2].tick_params(axis='x', labelrotation = 45)
        ax[2].set_title("Speed and Power per Direction")
    else:
        ax[2].axis("off")

    plt.tight_layout()
    return fig

# --- Model section (same as before) ---
def load_and_predict_model(model_name, model_version, new_data):
    model = mlflow.pyfunc.load_model(model_uri=f"models:/{model_name}/{model_version}")
    return model.predict(new_data)

# --- Simulate "future" data ---
def get_future_forecasts():
    """Load future forecasts from CSV (mimicking Influx future query)."""
    try:
        forecasts = read_csv_with_time_index("data/future.csv")
    except FileNotFoundError:
        print("No future.csv found, skipping forecast step.")
        return None
    # mimic selection of most recent source time
    if "Source_time" in forecasts.columns:
        newest_forecasts = forecasts.loc[forecasts["Source_time"] == forecasts["Source_time"].max()].copy()
        return newest_forecasts
    return forecasts

# Workaround
matplotlib.use('Agg')

# Enable autologging for scikit-learn
mlflow.sklearn.autolog()

# No need to manually log metrics - autologging handles:
# - Parameters
# - Metrics (R², MSE, MAE)
# - Model artifacts
# - Model signature
# - Feature importance (for supported models)

mlflow.set_tracking_uri("http://127.0.0.1:5000") # We set the MLFlow UI to display in our local host.

# --- Load from CSVs (instead of InfluxDB) ---
power_df = read_csv_with_time_index("data/power.csv")
wind_df = read_csv_with_time_index("data/weather.csv")

# --- Join datasets (as before) ---
joined_dfs = power_df.join(wind_df, how="inner").dropna(subset=["Total", "Speed"])

# --- Create and save EDA plots ---
eda_fig = create_eda_plots(joined_dfs)
eda_fig.savefig("eda_plots.png")
mlflow.log_artifact("eda_plots.png")
plt.close(eda_fig)

X = joined_dfs[["Speed", "Direction"]]
y = joined_dfs["Total"]

number_of_splits = 5
tscv = TimeSeriesSplit(number_of_splits)

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), ["Speed"]),
    ("cat", OneHotEncoder(handle_unknown='ignore'), ["Direction"])
])

# End any existing runs
mlflow.end_run()

# Start a new experiment for LinearRegression
mlflow.set_experiment("LinearRegression")
with mlflow.start_run(run_name="LinearRegression"):

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', LinearRegression())
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Save the model to a .pkl file
        joblib.dump(pipeline.named_steps["regressor"], "LinearRegression_model.pkl")
        joblib.dump(pipeline, "LinearRegression_pipeline.pkl")

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"linear_regression_predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"linear_regression_predictions_{i}.png")

# End any existing runs
mlflow.end_run()

# Start a new experiment for Ridge
mlflow.set_experiment("Ridge")
with mlflow.start_run(run_name="Ridge_tuning"):

    def objective(trial):
        # Setting nested=True will create a child run under the parent run.
        with mlflow.start_run(nested=True, run_name=f"Ridge_trial_{trial.number}") as child_run:
            ridge_alpha = trial.suggest_float("alpha", 0.1, 10.0)
            params = {
                "alpha": ridge_alpha,
            }
            # Log current trial's parameters
            # mlflow.log_params(params)

            # regressor_obj = Ridge(**params)
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ('regressor', Ridge(**params))
            ])
            pipeline.fit(X.iloc[train], y.iloc[train])

            y_pred = pipeline.predict(X.iloc[test])
            error = mean_squared_error(y.iloc[test], y_pred)
            # Log current trial's error metric
            # mlflow.log_metrics({"error": error})

            # Log the model file
            # mlflow.sklearn.log_model(regressor_obj)
            # Make it easy to retrieve the best-performing child run later
            trial.set_user_attr("run_id", child_run.info.run_id)
            return error

    n_trials = 30
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', Ridge(**study.best_params))
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Save the model to a .pkl file
        joblib.dump(pipeline.named_steps["regressor"], "Ridge_model.pkl")
        joblib.dump(pipeline, "Ridge_pipeline.pkl")

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"ridge_predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"ridge_predictions_{i}.png")
    

# End any existing runs
mlflow.end_run()

# Start a new experiment for RandomForestRegressor
mlflow.set_experiment("RandomForestRegressor")
with mlflow.start_run(run_name="RandomForestRegressor_tuning"):

    def objective(trial):
        # Setting nested=True will create a child run under the parent run.
        with mlflow.start_run(nested=True, run_name=f"RandomForestRegressor_trial_{trial.number}") as child_run:
            rf_max_depth = trial.suggest_int("max_depth", 2, 32)
            rf_n_estimators = trial.suggest_int("n_estimators", 50, 300, step=10)
            rf_max_features = trial.suggest_float("max_features", 0.2, 1.0)
            params = {
                "max_depth": rf_max_depth,
                "n_estimators": rf_n_estimators,
                "max_features": rf_max_features,
            }
            # Log current trial's parameters
            # mlflow.log_params(params)

            # regressor_obj = RandomForestRegressor(**params)
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ('regressor', RandomForestRegressor(**params))
            ])
            pipeline.fit(X.iloc[train], y.iloc[train])

            y_pred = pipeline.predict(X.iloc[test])
            error = mean_squared_error(y.iloc[test], y_pred)
            # Log current trial's error metric
            # mlflow.log_metrics({"error": error})

            # Log the model file
            # mlflow.sklearn.log_model(regressor_obj)
            # Make it easy to retrieve the best-performing child run later
            trial.set_user_attr("run_id", child_run.info.run_id)
            return error

    n_trials = 30
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', RandomForestRegressor(**study.best_params))
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Save the model to a .pkl file
        joblib.dump(pipeline.named_steps["regressor"], 'RandomForestRegressor_model.pkl')
        joblib.dump(pipeline, "RandomForestRegressor_pipeline.pkl")

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"rf_regressor_predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"rf_regressor_predictions_{i}.png")

# End any existing runs
mlflow.end_run()

# Start a new experiment for MLPRegressor
mlflow.set_experiment("MLPRegressor")
with mlflow.start_run(run_name="MLPRegressor_tuning"):

    def objective(trial):
        # Setting nested=True will create a child run under the parent run.
        with mlflow.start_run(nested=True, run_name=f"MLPRegressor_trial_{trial.number}") as child_run:
            mlp_hidden_layer_sizes = trial.suggest_categorical("hidden_layer_sizes", [(50,), (100,), (50,50), (100,50)])
            mlp_activation = trial.suggest_categorical("activation", ["relu", "tanh", "logistic"])
            mlp_solver = trial.suggest_categorical("solver", ["adam", "sgd"])
            params = {
                "hidden_layer_sizes": mlp_hidden_layer_sizes,
                "activation": mlp_activation,
                "solver": mlp_solver,
            }
            # Log current trial's parameters
            # mlflow.log_params(params)

            # regressor_obj = MLPRegressor(max_iter=500, **params)
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ('regressor', MLPRegressor(max_iter=500, **params))
            ])
            pipeline.fit(X.iloc[train], y.iloc[train])

            y_pred = pipeline.predict(X.iloc[test])
            error = mean_squared_error(y.iloc[test], y_pred)
            # Log current trial's error metric
            # mlflow.log_metrics({"error": error})

            # Log the model file
            # mlflow.sklearn.log_model(regressor_obj)
            # Make it easy to retrieve the best-performing child run later
            trial.set_user_attr("run_id", child_run.info.run_id)
            return error

    n_trials = 30
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', MLPRegressor(**study.best_params))
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Save the model to a .pkl file
        joblib.dump(pipeline.named_steps["regressor"], "MLPRegressor_model.pkl")
        joblib.dump(pipeline, "MLPRegressor_pipeline.pkl")

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"mlp_regressor_predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"mlp_regressor_predictions_{i}.png")

# End any existing runs
mlflow.end_run()

# Enable autologging for XGBoost
mlflow.xgboost.autolog()

# Start a new experiment for XGBRegressor
mlflow.set_experiment("XGBRegressor")
with mlflow.start_run(run_name="XGBRegressor_tuning"):

    def objective(trial):
        # Setting nested=True will create a child run under the parent run.
        with mlflow.start_run(nested=True, run_name=f"XGBRegressor_trial_{trial.number}") as child_run:
            xgb_max_depth = trial.suggest_int("max_depth", 2, 32)
            xgb_n_estimators = trial.suggest_int("n_estimators", 50, 300, step=10)
            xgb_learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3)
            params = {
                "max_depth": xgb_max_depth,
                "n_estimators": xgb_n_estimators,
                "learning_rate": xgb_learning_rate,
            }
            # Log current trial's parameters
            # mlflow.log_params(params)

            # regressor_obj = XGBRegressor(**params)
            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ('regressor', XGBRegressor(**params))
            ])
            pipeline.fit(X.iloc[train], y.iloc[train])

            y_pred = pipeline.predict(X.iloc[test])
            error = mean_squared_error(y.iloc[test], y_pred)
            # Log current trial's error metric
            # mlflow.log_metrics({"error": error})

            # Log the model file
            # mlflow.sklearn.log_model(regressor_obj)
            # Make it easy to retrieve the best-performing child run later
            trial.set_user_attr("run_id", child_run.info.run_id)
            return error

    n_trials = 30
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', XGBRegressor(**study.best_params))
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Save the model to a .pkl file
        joblib.dump(pipeline.named_steps["regressor"], "XGBRegressor_model.pkl")
        joblib.dump(pipeline, "XGBRegressor_pipeline.pkl")

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"xgb_regressor_predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"xgb_regressor_predictions_{i}.png")

# End any existing runs
mlflow.end_run()

########################################################################################################################
