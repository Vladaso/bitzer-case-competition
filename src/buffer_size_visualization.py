import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Adapt these imports as needed
from Energinet.energinet_data import get_price_data_for_optimization
from Energinet.EnerginetAPI import PriceArea

def load_predictions(pred_file: str) -> pd.DataFrame:
    df = pd.read_csv(pred_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    # rename for clarity
    df.rename(columns={"predictions": "buffer_hours"}, inplace=True)
    df.set_index("timestamp", inplace=True)
    return df

def main():
    # 1. Load predictions
    pred_path = "data/predictions.csv"
    predictions_df = load_predictions(pred_path)
    print("Predictions date range:", predictions_df.index.min(), "->", predictions_df.index.max())

    # 2. Load price data from Energinet (or your own CSV if needed)
    # Get a full week of data by setting buffer_size higher
    price_df = get_price_data_for_optimization(
        price_area=PriceArea.DK_EAST,
        buffer_size=24 * 7  # Request data for a week (24 hours * 7 days)
    )
    # Suppose price_df has columns ["timestamp", "price", "area"]
    price_df["timestamp"] = pd.to_datetime(price_df["timestamp"])
    price_df.set_index("timestamp", inplace=True)
    price_df.sort_index(inplace=True)
    print("Prices date range:", price_df.index.min(), "->", price_df.index.max())

    # 3. Choose a week to display
    # Start with a date and select 7 days forward
    start_date = pd.Timestamp("2025-01-15")  # Adjust to a date in your dataset
    end_date = start_date + pd.Timedelta(days=7)
    
    # Slice each DataFrame for that week
    pred_week = predictions_df.loc[start_date:end_date] if not predictions_df.empty else pd.DataFrame()
    price_week = price_df.loc[start_date:end_date] if not price_df.empty else pd.DataFrame()

    if pred_week.empty and price_week.empty:
        print(f"No data found for the week {start_date.date()} to {end_date.date()} in either dataset.")
        
        # If no data for that specific week, use the first week available in the price data
        if not price_df.empty:
            first_date = price_df.index.min()
            start_date = first_date
            end_date = start_date + pd.Timedelta(days=7)
            price_week = price_df.loc[start_date:end_date]
            print(f"Using available price data from {start_date.date()} to {end_date.date()} instead.")
        else:
            print("No data available at all.")
            return

    # 4. Plot week data
    fig, ax1 = plt.subplots(figsize=(15, 7))
    ax2 = ax1.twinx()

    # Plot the predictions (if any)
    if not pred_week.empty:
        ax1.plot(pred_week.index, pred_week["buffer_hours"], 
                 color="blue", label="Buffer Hours", linewidth=2)
        ax1.set_ylabel("Buffer Hours", color="blue", fontsize=12)
        # Add a horizontal line at the mean value
        mean_buffer = pred_week["buffer_hours"].mean()
        ax1.axhline(y=mean_buffer, color='blue', linestyle='--', alpha=0.5, 
                    label=f"Mean Buffer: {mean_buffer:.2f}h")
        
    # Plot the price (if any)
    if not price_week.empty:
        ax2.plot(price_week.index, price_week["price"], 
                 color="red", label="Price (DKK)", linewidth=2)
        ax2.set_ylabel("Price (DKK)", color="red", fontsize=12)
        # Add a horizontal line at the mean price
        mean_price = price_week["price"].mean()
        ax2.axhline(y=mean_price, color='red', linestyle='--', alpha=0.5,
                    label=f"Mean Price: {mean_price:.2f}")

    # Add day markers (vertical lines) for each day in the week
    current_date = start_date
    while current_date <= end_date:
        plt.axvline(x=current_date, color='gray', linestyle='-', alpha=0.3)
        current_date += pd.Timedelta(days=1)

    # Format x-axis
    ax1.set_xlabel("Date", fontsize=12)
    
    # Improve date formatting for week view
    plt.xticks(rotation=45)
    fig.autofmt_xdate()  # Rotate date labels
    
    # Add grid and title
    ax1.grid(True, alpha=0.3)
    plt.title(f"Weekly Data: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}", 
              fontsize=14)

    # Combine legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=10)

    # Add day names for better readability
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i in range(7):
        day_date = start_date + pd.Timedelta(days=i)
        # Place day name in the middle of the day
        day_middle = day_date + pd.Timedelta(hours=12)
        day_idx = day_date.weekday()
        ax1.text(day_middle, ax1.get_ylim()[0], days[day_idx], 
                ha='center', va='bottom', fontsize=10, alpha=0.7)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()