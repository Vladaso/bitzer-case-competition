import pandas as pd

from datetime import datetime, timedelta


from Energinet.EnerginetAPI import EnerginetAPI, PriceArea, SpotpriceQueryBuilder

def load_price_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    return df

def get_energinet_price_data(
    price_area=PriceArea.DK_WEST, 
    start_time=None, 
    end_time=None, 
    days_back=3
) -> pd.DataFrame:
    """
    Fetches electricity spot price data from the Energinet API and returns it as a DataFrame.
    
    Parameters:
        price_area (PriceArea): The price area to fetch data for (default: DK_WEST)
        start_time (datetime): Start time for the data (default: 3 days ago)
        end_time (datetime): End time for the data (default: now)
        days_back (int): If start_time is None, how many days back to fetch (default: 3)
    
    Returns:
        pd.DataFrame: DataFrame with columns [timestamp, price, price_eur, area]
    """
    # Set default times if not provided
    if end_time is None:
        end_time = datetime.now()
    if start_time is None:
        start_time = end_time - timedelta(days=days_back)
    
    # Initialize API and query builder
    api = EnerginetAPI()
    query = SpotpriceQueryBuilder()
    
    # Configure query
    (query.add_price_area(price_area)
          .set_start_time(start_time)
          .set_end_time(end_time))
    
    # Get data from API
    try:
        records = api.get_spotprice(query)
    except Exception as e:
        print(f"Error fetching data from Energinet API: {e}")
        # Return empty DataFrame with expected columns
        return pd.DataFrame(columns=["timestamp", "price", "price_eur", "area"])
    
    # Convert to DataFrame
    data = []
    for record in records:
        data.append({
            "timestamp": record.HourDK,  # Use Danish time for local decisions
            "price": record.SpotPriceDKK,  # DKK price
            "area": record.PriceArea  # Area code
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Sort by timestamp
    if not df.empty:
        df.sort_values("timestamp", inplace=True)
    
    return df

def get_price_data_for_optimization(buffer_size, price_area=PriceArea.DK_WEST):
    """
    Get appropriate amount of price data based on buffer size.
    Larger buffers require longer time horizons.
    
    Parameters:
        buffer_size (float): Size of the thermal buffer in kWh
        price_area (PriceArea): The price area to fetch data for
        
    Returns:
        pd.DataFrame: Price data with timestamp and price columns
    """

    days_back = 2
    # Get price data from Energinet
    price_df = get_energinet_price_data(
        price_area=price_area,
        days_back=days_back
    )

    """if price_df.empty:
        print("Warning: Could not fetch price data from Energinet API. Using synthetic prices.")
        # Create synthetic price data for testing
        now = datetime.now()
        hours = 24 * days_back
        timestamps = [now - timedelta(hours=h) for h in range(hours)]
        timestamps.reverse()  # Ascending order
        
        import numpy as np
        np.random.seed(42)
        hours_array = np.arange(hours)
        # Create a price pattern with peak during day and lower at night
        hour_of_day = [(t.hour) for t in timestamps]
        base_price = 0.3 + 0.2 * np.sin(2 * np.pi * (np.array(hour_of_day) - 6) / 24)
        price_noise = 0.05 * np.random.rand(hours)
        prices = base_price + price_noise
        
        price_df = pd.DataFrame({
            "timestamp": timestamps,
            "price": prices,
            "area": "SYNTHETIC"
        })
    """
    return price_df
