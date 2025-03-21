import pandas as pd
import math

from Energinet.energinet_data import get_price_data_for_optimization
from Energinet.EnerginetAPI import PriceArea

def load_price_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    return df

def find_optimal_charge_window(price_df: pd.DataFrame, buffers_df: pd.DataFrame):
    print("!!!", price_df['price'].values)

    # Calculate the number of hours needed to fill the buffer.
    T = 6
    #T = math.ceil(buffer_size / charge_rate_kw)
    prices = price_df["price"].values
    timestamps = price_df["timestamp"].values

    best_start_idx = None
    best_cost = float('inf')

    # sliding window
    for i in range(len(prices) - T + 1):
        window_cost = sum(prices[i:i+T])

        print("--- window cost", window_cost)
        print("### local best cost", best_cost)

        if window_cost < best_cost:
            best_cost = window_cost
            best_start_idx = i

    best_start = timestamps[best_start_idx]
    best_end = timestamps[best_start_idx + T - 1]

    print("!!!", best_start, best_end, best_cost)

    return best_start, best_end, best_cost


def find_global_optimal_value_SA(price_df: pd.DataFrame):
    pass

def determine_optimal_time_point_in_timespan(price_df, buffer_size, start, end, cost):
    data_point, cost = 0, 0

    for i in range(len(price_df)):
        price_data_point = price_df.iloc[i]

    return data_point, cost


def main():
    SAMPLE_BUFFER_SIZE = 5
    price_df = get_price_data_for_optimization(
        price_area=PriceArea.DK_EAST,  # instead of "DK2"
        buffer_size=SAMPLE_BUFFER_SIZE
    )


    print("@@@", price_df.head(24))
    start_time, end_time, cost = find_optimal_charge_window(price_df)
    schedule = determine_optimal_time_point_in_timespan(price_df, SAMPLE_BUFFER_SIZE, start_time, end_time, cost)


    print("Optimal charging schedule:")
    print(f"Start time: {schedule['optimal_start']}")
    print(f"End time:   {schedule['optimal_end']}")
    print(f"Total cost (sum of prices over the window): {schedule['total_cost']}")


    data_point, cost, = determine_optimal_time_point_in_timespan(price_df, SAMPLE_BUFFER_SIZE, schedule["optimal_start"], schedule["optimal_end"], schedule["total_cost"])
    #print(f"Optimal time point in the timespan: {data_point}")
    #print(f"Cost at this time point: {cost}")


if __name__ == "__main__":
    main()
