import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
from src.data_preprocessing import load_data

data_history = []
user_profiles = {}

def process_data(df):
    df['minute'] = df['timestamp'].dt.minute
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.date
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    return df.groupby(['day', 'hour', 'minute']).mean().reset_index()

def estimate_buffer(df):
    df['temp_drop'] = df['Input.THeatSupply'] - df['Input.THeatReturn']
    clusters = KMeans(n_clusters=3, random_state=42).fit(df[['temp_drop']])
    df['buffer_cluster'] = clusters.labels_
    return df

def train_energy_model(df):
    X = df[['Input.THeatSupply', 'Input.THeatReturn', 'Input.Troom', 'weather_temperature', 'weather_cloudiness', 'weather_wind_speed', 'hour_sin', 'hour_cos']]
    y = df['Power.Heating']
    model = RandomForestRegressor()
    model.fit(X, y)
    return model

def daily_update():
    global data_history, user_profiles
    new_data = load_data('Case data.csv')
    new_data = new_data[['timestamp', 'Input.THeatSupply', 'Input.THeatReturn', 'Input.Troom', 'weather_temperature', 'weather_cloudiness', 'weather_wind_speed', 'Power.Heating']]
    processed_data = process_data(new_data)
    data_history.append(processed_data)
    if len(data_history) > 30:
        data_history.pop(0)
    full_data = pd.concat(data_history)
    full_data = estimate_buffer(full_data)
    energy_model = train_energy_model(full_data)
    user_profiles['average_usage'] = full_data.groupby(['hour', 'minute'])['Power.Heating'].mean()
    return energy_model, user_profiles

daily_update()
