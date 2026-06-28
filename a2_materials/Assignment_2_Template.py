########################################################################################################################
# IMPORTS
# You absolutely need these
# from influxdb import InfluxDBClient   # REMOVED — no longer needed
import mlflow

# You will probably need these
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

# This are for example purposes. You may discard them if you don't use them.
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature
from urllib.parse import urlparse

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

# Enable autologging for scikit-learn
mlflow.sklearn.autolog()

mlflow.set_tracking_uri("http://127.0.0.1:5000") # We set the MLFlow UI to display in our local host.

# Start a run
with mlflow.start_run(run_name="LinearRegression"):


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

    X = joined_dfs[["Speed"]]
    y = joined_dfs["Total"]

    number_of_splits = 5
    tscv = TimeSeriesSplit(number_of_splits)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ])

    # Train and evaluate model using cross-validation
    for i, (train, test) in enumerate(tscv.split(X, y)):
        pipeline.fit(X.iloc[train], y.iloc[train])
        predictions = pipeline.predict(X.iloc[test])
        truth = y.iloc[test]

        # Plot predictions
        plt.figure()
        plt.plot(truth.index, truth.values, label="Truth")
        plt.plot(truth.index, predictions, label="Predictions")
        plt.legend()
        plt.savefig(f"predictions_{i}.png")
        plt.close()
        mlflow.log_artifact(f"predictions_{i}.png")

    # No need to manually log metrics - autologging handles:
    # - Parameters
    # - Metrics (R², MSE, MAE)
    # - Model artifacts
    # - Model signature
    # - Feature importance (for supported models)


    

########################################################################################################################
