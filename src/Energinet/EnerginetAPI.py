from abc import ABC, abstractmethod
from Energinet.Enums import PriceArea
from Energinet.DataTypes import SpotpriceRecord
import datetime
import requests
from urllib.parse import  quote
    
    
class SpotpriceQueryBuilder():
    def __init__(self):
        self.url = "api.energidataservice.dk/dataset/Elspotprices"
        self.price_areas = []
        self.start_time = ""
        self.end_time = ""
        self.use_filter = False


    def add_price_area(self, price_area: PriceArea) -> 'SpotpriceQueryBuilder':
        """Add a price area to the filter."""
        #https://api.energidataservice.dk/dataset/Elspotprices?offset=0&filter=%7B%22PriceArea%22:[%22NO2%22,%22DK2%22]
        self.price_areas.append("\"" + price_area.value + "\"")
        self.use_filter = True
        return self

    def set_start_time(self, start_time: datetime) -> 'SpotpriceQueryBuilder':
        """Set the start time. Must be date and full hours."""
        #https://api.energidataservice.dk/dataset/Elspotprices?offset=0&start=2025-03-20T00:00&end=2025-03-21T00:00&sort=HourUTC%20DESC
        self.start_time = start_time.strftime("%Y-%m-%dT%H:%M")
        self.use_filter = True
        return self

    def set_end_time(self, end_time: datetime) -> 'SpotpriceQueryBuilder':
        """Set the end time. Must be date and full hours."""
        self.end_time = end_time.strftime("%Y-%m-%dT%H:%M")
        self.use_filter = True
        return self
    def build_url(self) -> str:
        self.url += "?offset=0"
        if self.use_filter:
            #https://api.energidataservice.dk/dataset/Elspotprices?offset=0&start=2025-03-20T00:00&end=2025-03-21T00:00&filter=%7B%22PriceArea%22:[%22NO2%22]%7D&sort=HourUTC%20DESC
            self.url += "&filter={"
            
            if len(self.price_areas) != 0:
                self.url += "\"PriceArea\":[" + ",".join(self.price_areas) + "]"

            self.url += "}"
            
            if self.start_time != "":
                self.url += f"&start={self.start_time}"
            
            if self.end_time != "":
                self.url += f"&end={self.end_time}"
    
            
        #not needed, it's broken in python but it's the default anyways
        #self.url += "&sort=HourUTC%20DESC"
        
        #self.url = 'https://api.energidataservice.dk/dataset/Elspotprices?offset=0&filter={%22PriceArea%22:[%22DK1%22]}&start=2025-03-19T12:00&end=2025-03-20T12:00'
        return "https://" + quote(self.url, safe=":/?&=")
    


class EnerginetAPI():
    def get_spotprice(self, query_builder: SpotpriceQueryBuilder) -> [SpotpriceRecord]:        
        url = query_builder.build_url()
        json = requests.get(url).json().get("records")
        records = [SpotpriceRecord(datetime.datetime.fromisoformat(record["HourUTC"]), datetime.datetime.fromisoformat(record["HourDK"]), record["PriceArea"], record["SpotPriceEUR"], record["SpotPriceDKK"]) for record in json]
        return records