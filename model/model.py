import mlflow

# You will probably need these
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import mlflow.sklearn

# This are for example purposes. You may discard them if you don't use them.
import matplotlib
matplotlib.use('Agg')
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
from urllib.parse import urlparse
from xgboost import XGBRegressor

def read_csv_with_time_index(path):
    """Helper to read CSVs with a datetime index."""
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df

if __name__ == "__main__":
    # --- Load from CSVs (instead of InfluxDB) ---
    power_df = read_csv_with_time_index("data/power.csv")
    wind_df = read_csv_with_time_index("data/weather.csv")

    # --- Join datasets (as before) ---
    joined_dfs = power_df.join(wind_df, how="inner").dropna(subset=["Total", "Speed"])



    X = joined_dfs[["Speed", "Direction"]]
    y = joined_dfs["Total"]


    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ["Speed"]),
        ("cat", OneHotEncoder(handle_unknown='ignore'), ["Direction"])
    ])

    best_params = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.011744256279928702,
        "random_state": 42    
    }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ('regressor', XGBRegressor(**best_params))
    ])

    mlflow.set_experiment("Orkney-Wind-Final")

    with mlflow.start_run(run_name="final-deployment-model"):

        mlflow.log_param("model", "XGBRegressor")
        mlflow.log_param("features", "Speed, Direction")
        mlflow.log_param("target", "Total")
        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("max_depth", 5)
        mlflow.log_param("learning_rate", 0.011744256279928702)
        mlflow.log_param("preprocessing", "StandardScaler + OneHotEncoder")

        pipeline.fit(X, y)


        mlflow.sklearn.log_model(
                sk_model=pipeline,                                   
                artifact_path="model",
                registered_model_name="OrkneyWindPowerProd"

        )

        y_pred = pipeline.predict(X)

        mlflow.log_metric("MAE",  mean_absolute_error(y, y_pred))
        mlflow.log_metric("RMSE", np.sqrt(mean_squared_error(y, y_pred)))
        mlflow.log_metric("R2",   r2_score(y, y_pred))






