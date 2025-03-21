from datetime import datetime
from urllib.parse import urlsplit

import requests
from glances.plugins.ports import requests_tag
import requests
from EnerginetAPI import SpotpriceQueryBuilder, EnerginetAPI
from Enums import PriceArea

def energinet_query_builder():
    api = EnerginetAPI()
    query = SpotpriceQueryBuilder()
    start_time = datetime(2025, 3, 19, 12)
    end_time = datetime(2025, 3, 20, 12)
    (query.add_price_area(PriceArea.DK_WEST)
           .set_start_time(start_time)
           .set_end_time(end_time))
    
    data = api.get_spotprice(query)
    print(data)
    


if __name__ == "__main__":
    energinet_query_builder()