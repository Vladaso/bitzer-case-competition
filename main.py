import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl

from torch.utils.data import DataLoader, Dataset
# import wandb

# from pytorch_lightning.loggers import WandbLogger

from datetime import datetime

from src.data_preprocessing import load_data
import matplotlib.pyplot as plt


def process_data(df, desired_temperature, comfort_level):
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)

    df = df.resample("1min").mean()

    df["hour"] = df.index.hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["temp_drop"] = df["Input.THeatSupply"] - df["Input.THeatReturn"]
    df["rate_of_change"] = df["Input.Troom"].diff()

    df["rate_of_change"] = df["rate_of_change"].round(2)
    df = df[(df["rate_of_change"] < 0)]

    df["buffer_size"] = (
        df["Input.Troom"] - (desired_temperature - (1 - comfort_level))
    ) / abs(df["rate_of_change"])
    df["buffer_size"] = df["buffer_size"].apply(
        lambda x: max(0, x)
    )  # Ensure buffer is non-negative
    df["buffer_size"] = df["buffer_size"] / 60  # Convert to hours

    df.dropna(inplace=True)
    return df


class HeatPumpDataset(Dataset):
    def __init__(self, data, target_column, sequence_length=60):
        self.sequence_length = sequence_length
        self.data = data
        self.target = data[target_column].values
        self.features = data.drop(columns=[target_column]).values

    def __len__(self):
        return len(self.data) - self.sequence_length

    def __getitem__(self, index):
        x = self.features[index : index + self.sequence_length]
        y = self.target[index + self.sequence_length]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(
            y, dtype=torch.float32
        )


class HeatBufferModel(pl.LightningModule):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = nn.MSELoss()(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze()
        loss = nn.MSELoss()(y_hat, y)
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)


def load_model_and_predict(input_data, features):
    model = HeatBufferModel(input_size=len(features))
    model.load_state_dict(torch.load("heat_buffer_model.pth"))
    model.eval()

    predictions = []
    for i in range(len(input_data)):
        input_tensor = (
            torch.tensor(input_data.iloc[i].values, dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(0)
        )  # Ensure 3D shape
        buffer_hours = model(input_tensor).item()
        predictions.append(max(buffer_hours, 0))

    return predictions


def main(train_model=False):
    """
    Main function that either trains a new model or uses a pre-trained model.

    Parameters:
        train_model (bool): Whether to train a new model or use pre-trained
    """
    if train_model:
        # Execute the existing training code
        # wandb.init(project="case_competition")
        # wandb_logger = WandbLogger()

        raw_data = load_data("data/Case data.csv")
        desired_temperature = 27
        comfort_level = 0.5
        processed_data = process_data(raw_data, desired_temperature, comfort_level)

        features = [
            "Input.Troom",
            "weather_temperature",
            "weather_cloudiness",
            "weather_wind_speed",
            "hour_sin",
            "hour_cos",
            "temp_drop",
            "rate_of_change",
        ]

        dataset = HeatPumpDataset(
            processed_data[features + ["buffer_size"]], "buffer_size"
        )
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True)

        model = HeatBufferModel(input_size=len(features))
        trainer = pl.Trainer(
            max_epochs=50, accelerator="gpu" if torch.cuda.is_available() else "cpu"
        )  # logger=wandb_logger
        trainer.fit(model, dataloader)

        torch.save(model.state_dict(), "heat_buffer_model.pth")

        # Visualize predictions
        predictions = load_model_and_predict(processed_data[features], features)
        plt.figure(figsize=(10, 6))
        plt.plot(predictions, label="Predictions")
        plt.xlabel("Index")
        plt.ylabel("Buffer Hours")
        plt.title("Predicted Buffer Hours Over Time")
        plt.legend()
        plt.show()

        print("Model training complete and saved to 'heat_buffer_model.pth'")

    else:
        # Use the pre-trained model for optimization
        if not os.path.exists("heat_buffer_model.pth"):
            print("Error: Pre-trained model file not found. Running training first.")
            main(train_model=True)
        else:
            print("Using pre-trained model for optimization.")
            # results = run_heating_optimization()

            # Visualize results if needed
            print("\nOptimization complete!")


if __name__ == "__main__":
    # Set to True to train a new model, False to use pre-trained model
    main(train_model=False)
