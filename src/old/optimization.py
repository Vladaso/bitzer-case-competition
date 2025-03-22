import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

# Hypothetical import from your code
# from Energinet.energinet_data import get_price_data_for_optimization
# from Energinet.EnerginetAPI import PriceArea

def find_optimal_hour_block(hourly_prices: pd.Series, buffer_hours: float):
    window_size = int(math.ceil(buffer_hours))
    arr = hourly_prices.values
    if len(arr) < window_size:
        raise ValueError(f"Not enough hourly data for a {window_size}-hour block.")

    best_sum = np.inf
    best_idx = 0
    for i in range(len(arr) - window_size + 1):
        block_sum = arr[i : i + window_size].sum()
        if block_sum < best_sum:
            best_sum = block_sum
            best_idx = i

    block_start = hourly_prices.index[best_idx]
    block_end = block_start + pd.Timedelta(hours=window_size)
    return block_start, block_end, best_sum

def resample_hourly_to_minute(
    hourly_prices: pd.Series, start_t: pd.Timestamp, end_t: pd.Timestamp
) -> pd.Series:
    # Build a date_range for 1-min increments
    # Then forward-fill from the hourly series
    time_index = pd.date_range(start=start_t.floor("H"), end=end_t.ceil("H"), freq="H")
    # Forward-fill to ensure every hour from start to end is present
    hourly_filled = hourly_prices.reindex(time_index, method="ffill")

    # Now resample to 1-min steps
    minute_df = hourly_filled.to_frame("price").resample("T").ffill()

    # Keep only [start_t, end_t)
    minute_df = minute_df.loc[start_t:end_t]
    return minute_df["price"]

def find_precise_minute_block(minute_prices: pd.Series, buffer_minutes: int):
    if len(minute_prices) < buffer_minutes:
        raise ValueError("Not enough data for the minute-level block.")

    arr = minute_prices.values
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    # window_sums[i] = sum of arr[i : i + buffer_minutes]
    window_sums = cumsum[buffer_minutes:] - cumsum[:-buffer_minutes]
    min_idx = np.argmin(window_sums)
    cost = window_sums[min_idx]

    block_start = minute_prices.index[min_idx]
    block_end = block_start + pd.Timedelta(minutes=buffer_minutes)
    return block_start, block_end, cost

def find_lowest_minute_in_block(minute_prices: pd.Series, start_t: pd.Timestamp, end_t: pd.Timestamp):
    block_slice = minute_prices.loc[start_t:end_t]
    if block_slice.empty:
        return None, None
    lowest_ts = block_slice.idxmin()
    lowest_val = block_slice.min()
    return lowest_ts, lowest_val

def calculate_cost_savings(
    minute_prices: pd.Series,
    buffer_minutes: int,
    immediate_start: pd.Timestamp,
    chosen_start: pd.Timestamp
) -> float:
    """
    Compare cost of 'activate now' vs. 'activate at chosen_start' for the same buffer length.
    Return how many DKK are saved.
    """
    # Cost if we start immediately:
    if len(minute_prices.loc[immediate_start:]) < buffer_minutes:
        # If we can't even run a block from immediate_start, assume 0 cost or skip
        return 0.0
    cost_immediate = minute_prices.loc[immediate_start:].iloc[:buffer_minutes].sum()

    # Cost if we start at chosen_start:
    if len(minute_prices.loc[chosen_start:]) < buffer_minutes:
        return 0.0
    cost_chosen = minute_prices.loc[chosen_start:].iloc[:buffer_minutes].sum()

    return cost_immediate - cost_chosen

def main():
    # 1) Example: We get the next 48 hours of data for demonstration
    #    In your environment, you might do:
    #
    # buffer_time_T = 3.8
    # price_df = get_price_data_for_optimization(price_area=PriceArea.DK_EAST, buffer_size=buffer_time_T)
    #
    # Suppose 'price_df' has columns ["timestamp", "price"] in HOURLY steps. 
    # We'll emulate that with a local CSV for demonstration:

    # For demonstration, let's say we have "timestamp" + "price" columns in HOURLY data:
    price_df = pd.read_csv("data/demo_hourly_dk1.csv")  # your own dataset
    price_df["timestamp"] = pd.to_datetime(price_df["timestamp"])
    price_df.sort_values("timestamp", inplace=True)
    price_df.set_index("timestamp", inplace=True)
    hourly_series = price_df["price"]

    # We'll pick a buffer_time and a "chosen_ts" as if from your LSTM predictions
    chosen_ts = hourly_series.index[42]  # example
    buffer_time_hours = 3.8
    print(f"Chosen time: {chosen_ts}, predicted buffer={buffer_time_hours:.2f} hrs")

    # 2) Hourly block approach
    try:
        block_start, block_end, block_sum = find_optimal_hour_block(hourly_series, buffer_time_hours)
        print(f"Hourly block: {block_start} → {block_end}, cost={block_sum:.1f}")
    except ValueError as e:
        print("No feasible block:", e)
        return

    # 3) Convert that block region to minute-level
    buffer_mins = int(round(buffer_time_hours * 60))
    minute_series = resample_hourly_to_minute(hourly_series, block_start, block_end + pd.Timedelta(hours=1))

    try:
        m_start, m_end, m_cost = find_precise_minute_block(minute_series, buffer_mins)
        print(f"Minute block: {m_start} → {m_end}, cost={m_cost:.1f}")
    except ValueError as e:
        print("No minute-level block feasible:", e)
        return

    # 4) Single minute with lowest price in that block
    lowest_ts, lowest_val = find_lowest_minute_in_block(minute_series, m_start, m_end)
    print(f"Lowest minute in block: {lowest_ts}, price={lowest_val:.1f}")

    # 5) Calculate cost savings (optional)
    immediate_start = chosen_ts  # assume "activate right now"
    saved_dkk = calculate_cost_savings(minute_series, buffer_mins, immediate_start, m_start)
    print(f"Estimated cost saving vs immediate start: {saved_dkk:.1f} DKK")

    # 6) Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(hourly_series.index, hourly_series.values, "-o", label="Hourly Price (DKK)")
    plt.axvspan(block_start, block_end, color="orange", alpha=0.3,
                label=f"Optimal Hourly Block (cost={block_sum:.1f})")

    plt.axvline(m_start, color="green", linestyle="--", label="Minute-level Start")
    plt.axvline(m_end, color="red", linestyle="--", label="Minute-level End")
    if lowest_ts is not None:
        plt.scatter([lowest_ts], [lowest_val], s=100, c="purple",
                    label="Lowest Price Minute in Block", zorder=5)

    plt.title("Integrated Minute-level Heating Activation Schedule")
    plt.xlabel("Time")
    plt.ylabel("Price (DKK)")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    print("\nConceptual Explanation of Cost Savings:")
    print("We compare two scenarios for the same buffer duration:")
    print(" - Activating heating immediately at 'chosen_ts'.")
    print(" - Waiting until the discovered minute-level start 'm_start'.")
    print("In each scenario, we sum the cost over the next 'buffer_mins' minutes.")
    print("The difference is the estimated saving from shifting to the optimal time window.\n")

if __name__ == "__main__":
    main()
