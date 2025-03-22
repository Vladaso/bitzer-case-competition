import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def load_spot_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";")
    df["SpotPriceDKK"] = df["SpotPriceDKK"].str.replace(",", ".").astype(float)
    df["timestamp"] = pd.to_datetime(df["HourUTC"])
    df = df[df["PriceArea"] == "DK1"].sort_values("timestamp")
    return df


def load_predictions(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.set_index("timestamp", inplace=True)
    return df


def get_future_24h_data(spot_df: pd.DataFrame, start_time: pd.Timestamp) -> pd.Series:
    end_time = start_time + pd.Timedelta(hours=24)
    mask = (spot_df["timestamp"] >= start_time) & (spot_df["timestamp"] < end_time)
    subset = spot_df[mask].copy()
    if subset.empty:
        return pd.Series(dtype=float)
    # Average duplicates if any
    hourly_prices = subset.groupby("timestamp")["SpotPriceDKK"].mean().sort_index()
    return hourly_prices


def find_optimal_hour_block(hourly_series: pd.Series, buffer_hours: float):
    window_size = int(np.ceil(buffer_hours))
    arr = hourly_series.values
    if len(arr) < window_size:
        raise ValueError("Not enough hourly data for that block.")

    best_sum = np.inf
    best_idx = 0
    for i in range(len(arr) - window_size + 1):
        block_sum = arr[i : i + window_size].sum()
        if block_sum < best_sum:
            best_sum = block_sum
            best_idx = i

    block_start = hourly_series.index[best_idx]
    block_end = block_start + pd.Timedelta(hours=window_size)
    return block_start, block_end, best_sum


def build_minute_series(
    hourly_series: pd.Series, block_start: pd.Timestamp, block_end: pd.Timestamp
) -> pd.Series:
    extended_end = block_end + pd.Timedelta(hours=1)
    full_range = pd.date_range(
        start=hourly_series.index.min(), end=extended_end.ceil("H"), freq="H"
    )
    hourly_filled = hourly_series.reindex(full_range, method="ffill")

    minute_range = pd.date_range(
        start=block_start, end=extended_end, freq="T", inclusive="left"
    )
    minute_df = hourly_filled.to_frame(name="price").resample("T").ffill()
    minute_df = minute_df.loc[minute_range]
    return minute_df["price"]


def find_minute_block(minute_prices: pd.Series, buffer_minutes: int):
    arr = minute_prices.values
    if len(arr) < buffer_minutes:
        raise ValueError("Not enough data for minute-level block.")

    # Prefix-sum for efficient sliding window
    cumsum = np.cumsum(np.insert(arr, 0, 0))
    window_sums = cumsum[buffer_minutes:] - cumsum[:-buffer_minutes]
    min_idx = np.argmin(window_sums)
    cost = window_sums[min_idx]

    block_start = minute_prices.index[min_idx]
    block_end = block_start + pd.Timedelta(minutes=buffer_minutes)
    return block_start, block_end, cost


def main():
    spot_df = load_spot_data("data/Elspotprices_case_data_time_span.csv")
    preds_df = load_predictions("data/predictions.csv")

    chosen_ts = preds_df.index[51]  # Example row
    buffer_hours = preds_df.loc[chosen_ts, "predictions"]
    print(f"\nChosen timestamp: {chosen_ts}, buffer={buffer_hours:.2f} hours")

    future_24h = get_future_24h_data(spot_df, chosen_ts)
    if future_24h.empty:
        print("No DK1 data in the next 24h from that timestamp.")
        return

    try:
        hour_start, hour_end, hour_cost = find_optimal_hour_block(
            future_24h, buffer_hours
        )
        print(f"Hourly block: {hour_start} → {hour_end}, cost={hour_cost:.1f}")
    except ValueError as e:
        print("No feasible hourly block:", e)
        return

    buffer_mins = int(round(buffer_hours * 60))
    if buffer_mins < 1:
        print("Buffer <1 minute, skipping minute-level search.")
        return

    minute_prices = build_minute_series(future_24h, hour_start, hour_end)
    if len(minute_prices) < buffer_mins:
        print("Not enough minute data for that block.")
        return

    mstart, mend, mcost = find_minute_block(minute_prices, buffer_mins)
    print(f"Minute block: {mstart} → {mend}, cost={mcost:.1f}")

    # Find the single minute in [mstart, mend] with the lowest price
    sub_minutes = minute_prices.loc[mstart:mend]
    lowest_minute_ts = sub_minutes.idxmin()
    lowest_minute_val = sub_minutes.min()

    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(future_24h.index, future_24h.values, "-o", label="Hourly Price (DKK)")
    plt.axvspan(
        hour_start, hour_end, color="orange", alpha=0.3, label="Optimal Hourly Block"
    )
    plt.axvline(mstart, color="green", linestyle="--", label="Minute-level Start")
    plt.axvline(mend, color="red", linestyle="--", label="Minute-level End")

    # Mark the single minute in the block with the absolute lowest price
    plt.scatter(
        [lowest_minute_ts],
        [lowest_minute_val],
        s=100,
        c="purple",
        zorder=5,
        label="Lowest Price Minute in Block",
    )

    plt.title("Optimal Heating Activation Schedule")
    plt.xlabel("Time")
    plt.ylabel("Spot Price (DKK)")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
