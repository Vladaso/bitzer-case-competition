import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt


def load_spot_data(path):
    df = pd.read_csv(path, sep=";")
    df["SpotPriceDKK"] = df["SpotPriceDKK"].str.replace(",", ".").astype(float)
    df["timestamp"] = pd.to_datetime(df["HourUTC"])
    df = df[df["PriceArea"] == "DK1"].sort_values("timestamp")
    return df


def load_predictions(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.set_index("timestamp", inplace=True)
    return df


def next_24h_hourly(spot_df, start_t):
    end_t = start_t + pd.Timedelta(hours=24)
    subset = spot_df[(spot_df["timestamp"] >= start_t) & (spot_df["timestamp"] < end_t)]
    if subset.empty:
        return pd.Series(dtype=float)
    return subset.groupby("timestamp")["SpotPriceDKK"].mean().sort_index()


def find_hourly_block(hourly, buffer_hrs):
    length = int(math.ceil(buffer_hrs))
    arr = hourly.values
    if len(arr) < length:
        raise ValueError("Not enough data for block.")
    best_sum = np.inf
    idx = 0
    for i in range(len(arr) - length + 1):
        s = arr[i : i + length].sum()
        if s < best_sum:
            best_sum = s
            idx = i
    start = hourly.index[idx]
    end = start + pd.Timedelta(hours=length)
    return start, end, best_sum


def build_minute_prices(hourly, block_start, block_end):
    ext_end = block_end + pd.Timedelta(hours=1)
    rng = pd.date_range(hourly.index.min(), ext_end.ceil("H"), freq="H")
    filled = hourly.reindex(rng, method="ffill")
    minute_rng = pd.date_range(block_start, ext_end, freq="T", inclusive="left")
    df_min = (
        filled.to_frame("price")
        .resample("T")
        .ffill()
        .reindex(minute_rng, method="ffill")
    )
    return df_min["price"]


def find_minute_block(minute_series, buffer_mins):
    arr = minute_series.values
    if len(arr) < buffer_mins:
        raise ValueError("Not enough data.")
    csum = np.cumsum(np.insert(arr, 0, 0))
    sums = csum[buffer_mins:] - csum[:-buffer_mins]
    i = np.argmin(sums)
    cost = sums[i]
    start = minute_series.index[i]
    end = start + pd.Timedelta(minutes=buffer_mins)
    return start, end, cost


def compute_optimal_activation(spot_df, pred_timestamp, buffer_hrs):
    hr = next_24h_hourly(spot_df, pred_timestamp)
    if hr.empty:
        return None
    s, e, c = find_hourly_block(hr, buffer_hrs)
    block_mins = int(round(buffer_hrs * 60))
    if block_mins < 1:
        return {
            "prediction_timestamp": pred_timestamp,
            "buffer_hours": buffer_hrs,
            "hourly_block_start": s,
            "hourly_block_end": e,
            "hourly_block_cost": c,
            "minute_block_start": s,
            "minute_block_end": s,
            "minute_block_cost": 0,
            "lowest_minute_ts": s,
            "lowest_price_in_block": hr.loc[s],
        }
    mins = build_minute_prices(hr, s, e)
    ms, me, mc = find_minute_block(mins, block_mins)
    block_slice = mins.loc[ms:me]
    lw_ts = block_slice.idxmin()
    lw_val = block_slice.min()
    return {
        "prediction_timestamp": pred_timestamp,
        "buffer_hours": buffer_hrs,
        "hourly_block_start": s,
        "hourly_block_end": e,
        "hourly_block_cost": c,
        "minute_block_start": ms,
        "minute_block_end": me,
        "minute_block_cost": mc,
        "lowest_minute_ts": lw_ts,
        "lowest_price_in_block": lw_val,
    }


def visualize_optimal_activation(hourly_prices, result):
    import matplotlib.pyplot as plt

    if not result:
        return
    s = result["hourly_block_start"]
    e = result["hourly_block_end"]
    ms = result["minute_block_start"]
    me = result["minute_block_end"]
    lw_ts = result["lowest_minute_ts"]
    lw_val = result["lowest_price_in_block"]
    plt.figure(figsize=(12, 6))
    plt.plot(
        hourly_prices.index, hourly_prices.values, "-o", label="Hourly Price (DKK)"
    )
    plt.axvspan(s, e, color="orange", alpha=0.3, label="Optimal Hourly Block")
    plt.axvline(ms, color="green", linestyle="--", label="Minute-level Start")
    plt.axvline(me, color="red", linestyle="--", label="Minute-level End")
    plt.scatter(
        [lw_ts], [lw_val], c="purple", s=100, zorder=5, label="Lowest Price Minute"
    )
    plt.title("Optimal Heating Activation Schedule")
    plt.xlabel("Time")
    plt.ylabel("Spot Price (DKK)")
    plt.grid(True)
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def main():
    spot_df = load_spot_data("data/Elspotprices_case_data_time_span.csv")
    preds = load_predictions("data/predictions.csv")
    results = []
    for ts, row in preds.iterrows():
        res = compute_optimal_activation(spot_df, ts, row["predictions"])
        if res:
            results.append(res)
    pd.DataFrame(results).to_csv("optimization_results.csv", index=False)
    print("Saved results to optimization_results.csv")

    # Example visualization for a single row
    if results:
        example = results[0]
        hr_data = next_24h_hourly(spot_df, example["prediction_timestamp"])
        visualize_optimal_activation(hr_data, example)


if __name__ == "__main__":
    main()
