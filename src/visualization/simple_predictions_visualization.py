import pandas as pd
import matplotlib.pyplot as plt


def load_predictions(pred_file: str) -> pd.DataFrame:
    df = pd.read_csv(pred_file)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    # Rename column for clarity if it exists
    if "predictions" in df.columns:
        df.rename(columns={"predictions": "buffer_hours"}, inplace=True)
    df.set_index("timestamp", inplace=True)
    return df


def main():
    df = load_predictions("data/predictions.csv")
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df["buffer_hours"], label="Buffer Hours")
    plt.xlabel("Time")
    plt.ylabel("Buffer Hours")
    plt.title("Predicted Buffer Hours Over Time")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
