from abc import ABC, abstractmethod
from Enums import PriceArea
import datetime

class SpotpriceQueryFilter():
    def __init__(self): 
        self.price_areas = []
        self.start_time = ""
        self.end_time = ""
        self.use_filter = False

    def add_price_area(self, price_area: PriceArea) -> 'SpotpriceQueryFilter':
        """Add a price area to the filter."""
        #https://api.energidataservice.dk/dataset/Elspotprices?offset=0&filter=%7B%22PriceArea%22:[%22NO2%22,%22DK2%22]
        self.price_areas.append("%22" + price_area.value + "%22")
        self.use_filter = True
        return self

    def set_start_time(self, start_time: datetime) -> 'SpotpriceQueryFilter':
        """Set the start time. Must be date and full hours."""
        #https://api.energidataservice.dk/dataset/Elspotprices?offset=0&start=2025-03-20T00:00&end=2025-03-21T00:00&sort=HourUTC%20DESC
        self.start_time = start_time.strftime("%Y-%m-%dT%H:%M")
        self.use_filter = True
        return self
    
    def set_end_time(self, end_time: datetime) -> 'SpotpriceQueryFilter':
        """Set the end time. Must be date and full hours."""
        self.end_time = end_time.strftime("%Y-%m-%dT%H:%M")
        self.use_filter = True
        return self
    
class SpotpriceQueryBuilder():
    def __init__(self, base_url: str):
        self.url = base_url
        self.filter = SpotpriceQueryFilter()
        
    def build_url(self) -> str:
        self.url += "?offset=0"
        if self.filter.use_filter:
            self.url += "&filter={"
            
            if len(self.filter.price_areas) != 0:
                self.url += "%22PriceArea%22:[" + ",".join(self.filter.price_areas) + "]"

            self.url += "}"
            
            if self.filter.start_time != "":
                self.url += "&start=" + self.filter.start_time
            
            if self.filter.end_time != "":
                self.url += "&end=" + self.filter.end_time
        
            
        
        self.url += "&sort=HourUTC%20DESC"
            
        return self.url
    
    
