import pandas as pd
import argparse
import sys

def load_and_process_data(file_path, time_col):
    """
    Loads data from a CSV file, converts the specified time column to datetime,
    and sets it as the DataFrame index.
    
    Parameters:
        file_path (str): Path to the CSV file.
        time_col (str): Name of the column containing datetime values.
    
    Returns:
        pd.DataFrame: Processed DataFrame with the datetime column as index.
    """
    try:
        # Read CSV without automatic date parsing.
        df = pd.read_csv(file_path)
    except Exception as e:
        raise RuntimeError(f"Error reading the CSV file: {e}")
    
    # Check if the time column exists.
    if time_col not in df.columns:
        available = list(df.columns)
        raise ValueError(f"Time column '{time_col}' not found in CSV. Available columns: {available}")
    
    # Convert the specified time column to datetime.
    # Adjust the format parameter if you know the specific datetime format.
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    
    # Check if the conversion was successful.
    if df[time_col].isnull().all():
        raise ValueError(f"All values in column '{time_col}' could not be converted to datetime. "
                         "Please check the date format or source data.")
    
    # Set the time column as the index.
    df.set_index(time_col, inplace=True)
    return df



def main():
    parser = argparse.ArgumentParser(description="Load and preprocess CSV data with a datetime column.")
    parser.add_argument("file_path", type=str, help="Path to the CSV file")
    parser.add_argument("--time-col", type=str, default="TimeStamp", 
                        help="Name of the column containing datetime values (default: 'TimeStamp')")
    args = parser.parse_args()
    
    try:
        df = load_and_process_data(args.file_path, args.time_col)
        # Display results
        print("First 5 rows:")
        print(df.head())
        print("\nDataFrame info:")
        print(df.info())
        print("\nSummary statistics (describe):")
        print(df.describe())
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)

if __name__ == '__main__':
    main()

