from dataclasses import dataclass
from datetime import datetime


@dataclass
class SpotpriceRecord:
    HourUTC: datetime
    HourDK: datetime
    PriceArea: str
    SpotPriceEUR: float
    SpotPriceDKK: float