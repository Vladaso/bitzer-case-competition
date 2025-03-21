import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

# In‐memory storage for data history and user profiles
data_history = []
user_profiles = {}


def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the time-series heating data from a CSV file.

    Key steps:
      1. Reads the CSV and strips extra whitespace from column names.
      2. Converts the 'Time' column to datetime using the provided format.
      3. Sets the 'Time' column as the DataFrame index.
      4. Converts key columns to numeric types to ensure they are not dropped
         during numeric operations (like grouping and calculating means).

    Parameters
    ----------
    file_path : str
        Path to the CSV file.

    Returns
    -------
    df : pd.DataFrame
        The loaded DataFrame with a datetime index and key columns as numeric.
    """
    df = pd.read_csv(file_path, delimiter=",", low_memory=False)
    df.columns = df.columns.str.strip()

    # Convert 'Time' column to datetime and create a new column 'timestamp'
    df["timestamp"] = pd.to_datetime(
        df["Time"], format="%Y-%m-%d %H:%M:%S:%f", errors="coerce"
    )

    # Set the original 'Time' column as index
    df.set_index("Time", inplace=True)

    # Convert key columns to numeric (if they contain non-numeric strings, they'll be coerced to NaN)
    numeric_cols = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Tamb",
        "HeatPump.CapacityAct",
        "Power.Heating",
        "Input.Troom",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def summarize_data(df: pd.DataFrame) -> None:
    """
    Prints key summary information about the dataset.

    Displays:
      - Data shape
      - First 5 rows
      - DataFrame info (data types and memory usage)
      - Summary statistics for numeric columns
    """
    print("Data shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataFrame info:")
    df.info()
    print("\nSummary statistics (describe):")
    print(df.describe())


def plot_columns(df: pd.DataFrame, columns: list) -> None:
    """
    Plots specified columns from the DataFrame as time-series charts.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a DatetimeIndex.
    columns : list
        List of column names to plot.
    """
    for col in columns:
        if col in df.columns:
            plt.figure(figsize=(10, 6))
            df[col].plot(title=f"{col} over Time")
            plt.xlabel("Time")
            plt.ylabel(col)
            plt.show()
        else:
            print(f"Warning: Column '{col}' not found in DataFrame.")


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes the loaded DataFrame to extract time-based features and aggregate data.

    Steps:
      - Extracts 'minute', 'hour', and 'day' from the timestamp.
      - Computes sine and cosine transforms of the hour (for cyclic features).
      - Groups the data by day, hour, and minute and computes the mean for numeric columns.

    Returns the grouped DataFrame.
    """
    df["minute"] = df["timestamp"].dt.minute
    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.date
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # numeric_only=True ensures that only numeric columns are aggregated
    return df.groupby(["day", "hour", "minute"]).mean(numeric_only=True).reset_index()


def estimate_buffer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimates a buffer value using K-Means clustering on the temperature drop.

    Adds:
      - 'temp_drop': difference between Input.THeatSupply and Input.THeatReturn.
      - 'buffer_cluster': cluster label from KMeans.
    """
    df["temp_drop"] = df["Input.THeatSupply"] - df["Input.THeatReturn"]
    clusters = KMeans(n_clusters=3, random_state=42).fit(df[["temp_drop"]])
    df["buffer_cluster"] = clusters.labels_
    return df


def train_energy_model(df: pd.DataFrame):
    """
    Trains a RandomForestRegressor to predict 'Power.Heating' based on selected features.

    Features used:
      - Input.THeatSupply, Input.THeatReturn, Input.Troom, weather_temperature,
        weather_sunshine, weather_wind, hour_sin, and hour_cos.

    Returns the trained model.
    """
    available_features = []
    required_features = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Troom",
        "weather_temperature",
        "weather_sunshine",
        "weather_wind",
        "hour_sin",
        "hour_cos",
    ]
    for feature in required_features:
        if feature in df.columns:
            available_features.append(feature)
        else:
            print(
                f"Warning: Feature '{feature}' not found in DataFrame. Skipping in model training."
            )

    X = df[available_features]
    y = df["Power.Heating"]

    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)
    return model


def daily_update():
    """
    Loads the new data, processes it, and trains an energy model.

    Also:
      - Checks that required columns exist.
      - Adds default weather columns if missing.
      - Aggregates the data (using process_data).
      - Adds the processed data to a history list (limited to 30 updates).
      - Concatenates history into full_data.
      - Estimates buffer clusters and trains the model.
      - Computes average power usage grouped by hour and minute, storing it in user_profiles.

    Returns the trained energy model and the updated user_profiles.
    """
    global data_history, user_profiles
    new_data = load_data("data/Case data.csv")

    # Check for required columns
    required_columns = [
        "timestamp",
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Troom",
        "Power.Heating",
    ]
    for col in required_columns:
        if col not in new_data.columns:
            raise ValueError(f"Required column '{col}' not found in dataset")

    # Add default weather columns if missing
    if "weather_temperature" not in new_data.columns:
        print("Adding default weather_temperature column")
        new_data["weather_temperature"] = 20.0

    if "weather_sunshine" not in new_data.columns:
        print("Adding default weather_sunshine column")
        new_data["weather_sunshine"] = 0.0

    if "weather_wind" not in new_data.columns:
        print("Adding default weather_wind column")
        new_data["weather_wind"] = 0.0

    # Select only necessary columns
    new_data = new_data[
        [
            "timestamp",
            "Input.THeatSupply",
            "Input.THeatReturn",
            "Input.Troom",
            "weather_temperature",
            "weather_sunshine",
            "weather_wind",
            "Power.Heating",
        ]
    ]

    # Process the new data (extract time features and aggregate)
    processed_data = process_data(new_data)
    data_history.append(processed_data)

    # Limit history to the last 30 updates (if applicable)
    if len(data_history) > 30:
        data_history.pop(0)

    # Concatenate all processed history data
    full_data = pd.concat(data_history, ignore_index=True)

    # Estimate buffer clusters on full_data
    full_data = estimate_buffer(full_data)

    # Train the energy model
    energy_model = train_energy_model(full_data)

    # Compute average power usage grouped by hour and minute and store in user_profiles
    avg_usage = full_data.groupby(["hour", "minute"])["Power.Heating"].mean()
    user_profiles["average_usage"] = avg_usage.to_dict()

    return energy_model, user_profiles


def main():
    """
    Main function:
      - Calls daily_update to process data and train the model.
      - Prints model training confirmation.
      - Displays the average power usage profiles.
      - Loads the raw data and plots several key columns.
    """
    energy_model, profiles = daily_update()
    print("Energy Model Trained.")
    print("\nUser Profiles (Average Power.Heating by Hour and Minute):")

    for key, value in profiles["average_usage"].items():
        print(f"Hour, Minute: {key} -> Average Power.Heating: {value}")

    # Load raw data again for plotting (for visual verification)
    df = load_data("data/Case data.csv")
    plot_columns(
        df,
        [
            "Input.THeatSupply",
            "Input.THeatReturn",
            "Input.Tamb",
            "HeatPump.CapacityAct",
        ],
    )
    print("Finished!")


if __name__ == "__main__":
    main()
