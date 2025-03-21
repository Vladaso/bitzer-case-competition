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
    Loads the time-series heating data from a CSV file into a Pandas DataFrame.
    - Strips extra whitespace from column names.
    - Converts the 'Time' column to datetime and creates a 'timestamp' column.
    - Sets the original 'Time' column as the index.
    - Converts key columns to numeric using float32 for memory efficiency.
    """
    # Read the entire CSV (alternatively, you could use usecols to limit the columns)
    df = pd.read_csv(file_path, delimiter=",", low_memory=False)
    df.columns = df.columns.str.strip()

    # Convert 'Time' column to datetime and create a new column 'timestamp'
    df["timestamp"] = pd.to_datetime(
        df["Time"], format="%Y-%m-%d %H:%M:%S:%f", errors="coerce"
    )

    # Set the original 'Time' column as index
    df.set_index("Time", inplace=True)

    # Convert selected columns to numeric (using float32 to reduce memory usage)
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
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    return df

def summarize_data(df: pd.DataFrame) -> None:
    """
    Prints summary information about the dataset:
      - Data shape, first 5 rows, DataFrame info, and descriptive statistics.
    Uses a sample for describe() if a MemoryError occurs.
    """
    print("Data shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataFrame info:")
    df.info()
    print("\nSummary statistics (describe):")
    try:
        print(df.describe())
    except MemoryError:
        print("MemoryError encountered during describe(). Using a sample of 10000 rows:")
        print(df.sample(n=10000).describe())

def plot_columns(df: pd.DataFrame, columns: list) -> None:
    """
    Plots each specified column from the DataFrame as a time-series chart.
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
    Processes the DataFrame by:
      - Extracting 'minute', 'hour', and 'day' from the timestamp.
      - Computing sine and cosine transformations of the hour (for cyclic features).
      - Grouping data by day, hour, and minute and computing the mean for numeric columns.
    """
    df["minute"] = df["timestamp"].dt.minute
    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.date
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    # numeric_only=True to aggregate only numeric columns
    return df.groupby(["day", "hour", "minute"]).mean(numeric_only=True).reset_index()

def estimate_buffer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimates a "buffer" value by computing the temperature drop (supply minus return)
    and then uses K-Means clustering (with 3 clusters) to assign a cluster label.
    The result is added as two new columns: 'temp_drop' and 'buffer_cluster'.
    """
    df["temp_drop"] = df["Input.THeatSupply"] - df["Input.THeatReturn"]
    clusters = KMeans(n_clusters=3, random_state=42).fit(df[["temp_drop"]])
    df["buffer_cluster"] = clusters.labels_
    return df

def train_energy_model(df: pd.DataFrame):
    """
    Trains a RandomForestRegressor to predict 'Power.Heating' based on selected features.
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
            print(f"Warning: Feature '{feature}' not found in DataFrame. Skipping in model training.")

    X = df[available_features]
    y = df["Power.Heating"]

    model = RandomForestRegressor(random_state=42)
    model.fit(X, y)
    return model

def daily_update():
    """
    Loads new data from the CSV, processes it, and trains an energy model.
    Also, it:
      - Verifies required columns.
      - Adds default weather columns if missing.
      - Aggregates the data.
      - Appends the processed data to an in-memory history (keeping only the last 30 updates).
      - Estimates buffer clusters and trains the energy model.
      - Computes average power usage by hour and minute and stores this in user_profiles.
    Returns the trained energy model and the updated user_profiles.
    """
    global data_history, user_profiles
    new_data = load_data("data/Case data.csv")

    # Check for required columns
    required_columns = ["timestamp", "Input.THeatSupply", "Input.THeatReturn", "Input.Troom", "Power.Heating"]
    for col in required_columns:
        if col not in new_data.columns:
            raise ValueError(f"Required column '{col}' not found in dataset")

    # Add default weather columns if they are missing
    if "weather_temperature" not in new_data.columns:
        print("Adding default weather_temperature column")
        new_data["weather_temperature"] = 20.0
    if "weather_sunshine" not in new_data.columns:
        print("Adding default weather_sunshine column")
        new_data["weather_sunshine"] = 0.0
    if "weather_wind" not in new_data.columns:
        print("Adding default weather_wind column")
        new_data["weather_wind"] = 0.0

    # Select only the necessary columns
    new_data = new_data[["timestamp", "Input.THeatSupply", "Input.THeatReturn", "Input.Troom",
                         "weather_temperature", "weather_sunshine", "weather_wind", "Power.Heating"]]

    # Process the new data
    processed_data = process_data(new_data)
    data_history.append(processed_data)
    if len(data_history) > 30:
        data_history.pop(0)

    # Concatenate history
    full_data = pd.concat(data_history, ignore_index=True)
    full_data = estimate_buffer(full_data)
    energy_model = train_energy_model(full_data)
    avg_usage = full_data.groupby(["hour", "minute"])["Power.Heating"].mean()
    user_profiles["average_usage"] = avg_usage.to_dict()
    return energy_model, user_profiles

def main():
    """
    Main function that:
      - Calls daily_update to process data and train the model.
      - Prints confirmation and user profiles.
      - Loads raw data again for visual inspection via plotting.
    """
    energy_model, profiles = daily_update()
    print("Energy Model Trained.")
    print("\nUser Profiles (Average Power.Heating by Hour and Minute):")
    for key, value in profiles["average_usage"].items():
        print(f"Hour, Minute: {key} -> Average Power.Heating: {value}")
    df = load_data("data/Case data.csv")
    plot_columns(df, ["Input.THeatSupply", "Input.THeatReturn", "Input.Tamb", "HeatPump.CapacityAct"])
    print("Finished!")

if __name__ == "__main__":
    main()
