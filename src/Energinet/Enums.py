from enum import Enum

class PriceArea(Enum):
    # https://eepublicdownloads.entsoe.eu/clean-documents/nc-tasks/SDAC%20costs%20coefficient%20%E2%80%93%2017.06.2021.pdf
    DE = "DE"
    DK_WEST =  "DK1"
    DK_EAST =  "DK2"
    NORWAY_2 = "NO2"
    SWEDEN_3 = "SE3"
    SWEDEN_4 = "SE4"
    