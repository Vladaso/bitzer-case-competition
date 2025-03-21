import pandas as pd
import matplotlib.pyplot as plt

def load_data(file_path: str, chunksize: int = 100000) -> pd.DataFrame:
    """
    Loads the time series heating data from a CSV file into a Pandas DataFrame
    by reading the file in chunks to avoid out-of-memory errors.
    
    The function:
      1. Reads the CSV file in chunks.
      2. Strips extra whitespace from column names.
      3. Converts the 'Time' column to datetime (storing it in a new 'timestamp' column).
      4. Sets the 'Time' column as the index.
      5. Converts selected key columns to numeric.
    
    Parameters
    ----------
    file_path : str
        Full path to the CSV file.
    chunksize : int, optional
        Number of rows per chunk (default is 100,000).
    
    Returns
    -------
    df : pd.DataFrame
        The full concatenated DataFrame.
    """
    # List to hold chunks
    chunks = []
    
    # Optionally, specify only the columns you need if you want to reduce memory:
    # use_cols = ["Time", "Input.THeatSupply", "Input.THeatReturn", "Input.Tamb", "HeatPump.CapacityAct"]
    
    # Iterate over the file in chunks
    for chunk in pd.read_csv(file_path, delimiter=",", low_memory=False, chunksize=chunksize):
        # Strip whitespace from column names
        chunk.columns = chunk.columns.str.strip()
        
        # Convert 'Time' column to datetime and store in a new 'timestamp' column
        chunk["timestamp"] = pd.to_datetime(chunk["Time"], format="%Y-%m-%d %H:%M:%S:%f", errors="coerce")
        
        # Set the 'Time' column as the index
        chunk.set_index("Time", inplace=True)
        
        # Convert selected columns to numeric (if they exist in the chunk)
        numeric_cols = [
            "Input.THeatSupply",
            "Input.THeatReturn",
            "Input.Tamb",
            "HeatPump.CapacityAct",
        ]
        for col in numeric_cols:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
                
        chunks.append(chunk)
    
    # Concatenate all chunks
    df = pd.concat(chunks)
    return df

def summarize_data(df: pd.DataFrame) -> None:
    """Prints basic summary information about the DataFrame."""
    print("Data shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataFrame info:")
    df.info()
    print("\nSummary statistics (describe):")
    print(df.describe())

def plot_columns(df: pd.DataFrame, columns: list) -> None:
    """Plots specified columns as time-series charts."""
    for col in columns:
        if col in df.columns:
            plt.figure(figsize=(10, 6))
            df[col].plot(title=f"{col} over Time")
            plt.xlabel("Time")
            plt.ylabel(col)
            plt.show()
        else:
            print(f"Warning: Column '{col}' not found in DataFrame.")

def main():
    file_path = "data/Case data.csv"
    df = load_data(file_path)
    summarize_data(df)
    columns_to_plot = [
        "Input.THeatSupply",
        "Input.THeatReturn",
        "Input.Tamb",
        "HeatPump.CapacityAct",
    ]
    plot_columns(df, columns_to_plot)

if __name__ == "__main__":
    main()

