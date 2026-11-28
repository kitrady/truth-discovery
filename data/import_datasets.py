from enum import StrEnum
import pandas as pd
from pathlib import Path

class FlightData(StrEnum):
    SOURCE = "source"
    FLIGHT_NUM = "flight#"
    SCHEDULED_DEPARTURE = "scheduled departure"
    ACTUAL_DEPARTURE = "actual departure"
    DEPARTURE_GATE = "departure gate"
    SCHEDULED_ARRIVAL = "scheduled arrival"
    ACTUAL_ARRIVAL = "actual arrival"
    ARRIVAL_GATE = "arrival gate"


def load_flight_data(raw_data_dir: Path, is_gold_standard: bool=False) -> pd.DataFrame:
    flight_dataframes = []

    for file in raw_data_dir.rglob("*.txt"):
        data = pd.read_csv(file, sep='\t', header=None, encoding="latin-1")

        if not is_gold_standard:
            data.set_index(0, inplace=True)

        data.columns = [
            FlightData.FLIGHT_NUM,
            FlightData.SCHEDULED_DEPARTURE,
            FlightData.ACTUAL_DEPARTURE,
            FlightData.DEPARTURE_GATE,
            FlightData.SCHEDULED_ARRIVAL,
            FlightData.ACTUAL_ARRIVAL,
            FlightData.ARRIVAL_GATE
        ]
        flight_dataframes.append(data)

    return pd.concat(flight_dataframes)


class RTEData(StrEnum):
    ANNOTATOR = "Annotator"
    ITEM = "Item"
    CATEGORY = "Category"
    GOLD = "Gold"


def load_rte_data(raw_data_dir: Path) -> pd.DataFrame:
    rte_dataframes = []

    for file in raw_data_dir.rglob("*.csv"):
        data = pd.read_csv(file, sep=',', header=0)
        rte_dataframes.append(data)

    return pd.concat(rte_dataframes)
