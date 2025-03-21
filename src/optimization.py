import pandas as pd
import math

def load_price_data(file_path: str) -> pd.DataFrame:
    # Load the electricity price data from a CSV file.
    # The CSV file is assumed to have columns 'timestamp' and 'price'.
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    return df

def find_optimal_charge_window(price_df: pd.DataFrame, buffer_size_kwh: float, charge_rate_kw: float):
    # Calculate the number of hours needed to fill the buffer.


    #T = 2
    T = math.ceil(buffer_size_kwh / charge_rate_kw)
    prices = price_df["price"].values
    timestamps = price_df["timestamp"].values
    best_start_idx = None
    best_cost = float('inf')

    # sliding window
    for i in range(len(prices) - T + 1):
        window_cost = sum(prices[i:i+T])
        if window_cost < best_cost:
            best_cost = window_cost
            best_start_idx = i

    best_start = timestamps[best_start_idx]
    best_end = timestamps[best_start_idx + T - 1]

    return best_start, best_end, best_cost

def determine_optimal_charging_schedule(price_df: pd.DataFrame, buffer_size_kwh: float, charge_rate_kw: float):

    start, end, cost = find_optimal_charge_window(price_df, buffer_size_kwh, charge_rate_kw)
    return {"optimal_start": start, "optimal_end": end, "total_cost": cost}


def determine_optimal_time_point_in_timespan(price_df, buffer_size_kwh, charge_rate_kw, start, end, cost):
    data_point, cost = 0, 0
    return data_point, cost


def main():
    price_df = load_price_data("energinet_prices.csv")

    buffer_size_kwh = 20.0
    charge_rate_kw = 5.0

    schedule = determine_optimal_charging_schedule(price_df, buffer_size_kwh, charge_rate_kw)
    print("Optimal charging schedule:")
    print(f"Start time: {schedule['optimal_start']}")
    print(f"End time:   {schedule['optimal_end']}")
    print(f"Total cost (sum of prices over the window): {schedule['total_cost']}")

    data_point, cost, = determine_optimal_time_point_in_timespan(price_df, buffer_size_kwh, charge_rate_kw, schedule["optimal_start"], schedule["optimal_end"], schedule["total_cost"])
    print(f"Optimal time point in the timespan: {data_point}")
    print(f"Cost at this time point: {cost}")


if __name__ == "__main__":
    main()
