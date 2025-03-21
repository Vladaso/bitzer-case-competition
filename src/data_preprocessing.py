import pandas as pd
import matplotlib.pyplot as plt


def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the time series heating data from a CSV file into a Pandas DataFrame.
    Ensures 'Time' column is converted to datetime and set as index.
    Additionally, converts key columns to numeric to avoid type issues.

    Parameters
    ----------
    file_path : str
        Full path to the CSV file containing the data.

    Returns
    -------
    df : pd.DataFrame
        Pandas DataFrame containing the loaded data, with 'Time' set as a datetime index
        and certain columns forced to numeric types.
    """

    # -----------------------------
    # 1. Read CSV with optional 'usecols' if needed
    #    If memory usage is high, consider specifying only the columns you need:
    # use_cols = ["Time", "Input.THeatSupply", "Input.THeatReturn", "Input.Tamb", "HeatPump.CapacityAct"]
    # df = pd.read_csv(file_path, usecols=use_cols, delimiter=",", low_memory=False)
    # -----------------------------

    # For now, read everything
    df = pd.read_csv(file_path, delimiter=",", low_memory=False)

    # Strip whitespace from column names so that spaces before titles are removed
    df.columns = df.columns.str.strip()

    # Convert 'Time' column to datetime
    df["timestamp"] = pd.to_datetime(
        df["Time"], format="%Y-%m-%d %H:%M:%S:%f", errors="coerce"
    )

    # Set the 'Time' column as the index
    df.set_index("Time", inplace=True)

    # 2. Convert relevant columns to numeric up front
    #    Add more columns here if you want them numeric
    numeric_cols = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Tamb",
        "HeatPump.CapacityAct",
    ]
    for col in numeric_cols:
        if col in df.columns:
            # Convert to numeric, coerce errors to NaN
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def summarize_data(df: pd.DataFrame) -> None:
    """
    Prints out key summary information about the dataset,
    such as shape, head, info, and basic descriptive statistics.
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
    Plots each column in `columns` as a separate time-series chart,
    using Matplotlib. Each column receives its own plot.
    """
    for col in columns:
        if col in df.columns:
            # Now that we converted in load_data, we don't need repeated to_numeric calls.
            # numeric_data = pd.to_numeric(df[col], errors="coerce")  # not needed anymore
            numeric_data = df[col]

            # Check if we have any valid data
            if numeric_data.notna().sum() == 0:
                print(f"Warning: No numeric data found in column '{col}' to plot.")
                continue

            plt.figure(figsize=(10, 6))  # Slightly bigger figure
            numeric_data.plot()
            plt.xlabel("Time")
            plt.ylabel(col)
            plt.title(f"{col} over Time")
            plt.show()
        else:
            print(f"Warning: Column '{col}' not found in DataFrame.")


# Optional example of daily resample & plot
def plot_daily_averages(df, column):
    """
    Example function that resamples daily means of a column and plots it.
    Only relevant if you want daily aggregates.
    """
    # Ensure your index is a DatetimeIndex
    # (In principle, we already did that in load_data, but let's be sure.)
    df.index = pd.to_datetime(df.index, errors="coerce")

    # Resample daily
    daily = df[column].resample("D").mean()

    plt.figure(figsize=(10, 6))
    daily.plot()
    plt.title(f"Daily Average of {column}")
    plt.xlabel("Date")
    plt.ylabel(column)
    plt.show()


def main():
    """
    Main function that ties everything together:
      1. Loads the DataFrame
      2. Summarizes the DataFrame
      3. Plots specified columns
      4. (Optionally) plot daily averages
    """
    # Path to CSV file
    file_path = "data/Case data.csv"

    # 1. Load the data (with numeric conversions)
    df = load_data(file_path)

    # 2. Print out some basic summary information
    summarize_data(df)

    # 3. Plot some relevant columns
    columns_to_plot = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Tamb",
        "HeatPump.CapacityAct",
    ]
    plot_columns(df, columns_to_plot)

    # 4. Optionally plot daily averages if you want to see daily trends
    # plot_daily_averages(df, "Input.THeatSupply")


if __name__ == "__main__":
    main()
