import pandas as pd
import numpy as np
import math


def load_spot_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";")
    df["SpotPriceDKK"] = df["SpotPriceDKK"].str.replace(",", ".").astype(float)
    df["timestamp"] = pd.to_datetime(df["HourUTC"])
    df = df[df["PriceArea"] == "DK1"].sort_values("timestamp")
    return df


def load_predictions(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").set_index("timestamp")
    return df


def get_next_24h_data(spot_df: pd.DataFrame, start_t: pd.Timestamp) -> pd.Series:
    end_t = start_t + pd.Timedelta(hours=24)
    subset = spot_df[(spot_df["timestamp"] >= start_t) & (spot_df["timestamp"] < end_t)]
    if subset.empty:
        return pd.Series(dtype=float)
    hourly = subset.groupby("timestamp")["SpotPriceDKK"].mean().sort_index()
    return hourly


def find_hourly_block(hourly_prices: pd.Series, buffer_hours: float):
    length = int(math.ceil(buffer_hours))
    arr = hourly_prices.values
    if len(arr) < length:
        raise ValueError("Not enough hourly data for block.")
    best_sum = np.inf
    best_idx = 0
    for i in range(len(arr) - length + 1):
        window_sum = arr[i : i + length].sum()
        if window_sum < best_sum:
            best_sum = window_sum
            best_idx = i
    start = hourly_prices.index[best_idx]
    end = start + pd.Timedelta(hours=length)
    return start, end, best_sum


def build_minute_prices(
    hourly_series: pd.Series, block_start: pd.Timestamp, block_end: pd.Timestamp
) -> pd.Series:
    extended_end = block_end + pd.Timedelta(hours=1)
    hours_index = pd.date_range(
        hourly_series.index.min(), extended_end.ceil("H"), freq="H"
    )
    filled = hourly_series.reindex(hours_index, method="ffill")
    minute_range = pd.date_range(block_start, extended_end, freq="T", inclusive="left")
    df_min = (
        filled.to_frame(name="price")
        .resample("T")
        .ffill()
        .reindex(minute_range, method="ffill")
    )
    return df_min["price"]


def find_minute_block(minute_series: pd.Series, buffer_minutes: int):
    arr = minute_series.values
    if len(arr) < buffer_minutes:
        raise ValueError("Not enough minute data for block.")
    csum = np.cumsum(np.insert(arr, 0, 0))
    window_sums = csum[buffer_minutes:] - csum[:-buffer_minutes]
    idx = np.argmin(window_sums)
    cost = window_sums[idx]
    start = minute_series.index[idx]
    end = start + pd.Timedelta(minutes=buffer_minutes)
    return start, end, cost


def main():
    spot_df = load_spot_data("data/Elspotprices_case_data_time_span.csv")
    preds_df = load_predictions("data/predictions.csv")
    results = []

    for ts, row in preds_df.iterrows():
        buffer_hrs = row["predictions"]
        future_24h = get_next_24h_data(spot_df, ts)
        if future_24h.empty:
            continue
        try:
            hstart, hend, hcost = find_hourly_block(future_24h, buffer_hrs)
        except ValueError:
            continue

        block_mins = int(round(buffer_hrs * 60))
        if block_mins < 1:
            continue
        minute_prices = build_minute_prices(future_24h, hstart, hend)
        try:
            mstart, mend, mcost = find_minute_block(minute_prices, block_mins)
        except ValueError:
            continue

        block_slice = minute_prices.loc[mstart:mend]
        lowest_ts = block_slice.idxmin()
        lowest_val = block_slice.min()

        results.append(
            {
                "prediction_timestamp": ts,
                "buffer_hours": buffer_hrs,
                "hourly_block_start": hstart,
                "hourly_block_end": hend,
                "hourly_block_cost": hcost,
                "minute_block_start": mstart,
                "minute_block_end": mend,
                "minute_block_cost": mcost,
                "lowest_minute_in_block": lowest_ts,
                "lowest_price_in_block": lowest_val,
            }
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv("optimization_results.csv", index=False)
    print("Saved results to optimization_results.csv")


if __name__ == "__main__":
    main()
