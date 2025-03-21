import pandas as pd
import matplotlib.pyplot as plt

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the time series heating data from a CSV file into a Pandas DataFrame.
    Ensures 'Time' column is converted to datetime and set as index.
    
    Parameters
    ----------
    file_path : str
        Full path to the CSV file containing the data.

    Returns
    -------
    df : pd.DataFrame
        Pandas DataFrame containing the loaded data, with 'Time' set as a datetime index.
    """
    # Read CSV
    df = pd.read_csv(file_path, delimiter=",")
    
    # Convert 'Time' column to datetime 
    # (Assuming the column is named 'Time' exactly as in your snippet)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    
    # Set time column as index
    df.set_index("Time", inplace=True)
    
    return df


def summarize_data(df: pd.DataFrame) -> None:
    """
    Prints out key summary information about the dataset,
    such as shape, head, info, and basic descriptive statistics.
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame for which to print summary information.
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
    
    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing the columns to be plotted, indexed by Time.
    columns : list
        A list of column names (strings) to plot.
    """
    # Loop over the list of columns and generate one figure per column
    for col in columns:
        if col in df.columns:
            plt.figure()  # create a separate figure
            df[col].plot()
            plt.xlabel("Time")
            plt.ylabel(col)
            plt.title(f"{col} over Time")
            plt.show()
        else:
            print(f"Warning: Column '{col}' not found in DataFrame.")


def main():
    """
    Main function that ties everything together:
      1. Loads the DataFrame
      2. Summarizes the DataFrame
      3. Plots specified columns
    """
    # Path to CSV file
    file_path = "Documentation/Case data.csv"
    
    # 1. Load the data
    df = load_data(file_path)
    
    # 2. Print out some basic summary information
    summarize_data(df)
    
    # 3. Plot some relevant columns
    #    Adjust or extend this list to whichever columns you need to visualize.
    columns_to_plot = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Tamb",
        "HeatPump.CapacityAct",
    ]
    plot_columns(df, columns_to_plot)


# If you want to run this as a standalone script,
# you can uncomment the following lines:
if __name__ == "__main__":
    main()
