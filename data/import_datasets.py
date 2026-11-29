import pandas as pd

from enum import StrEnum
from pathlib import Path

class FlightData(StrEnum):
    """
    An enum of flight data column names so column names are never typo-ed.
    """
    SOURCE = "source"
    FLIGHT_NUM = "flight#"
    SCHEDULED_DEPARTURE = "scheduled departure"
    ACTUAL_DEPARTURE = "actual departure"
    DEPARTURE_GATE = "departure gate"
    SCHEDULED_ARRIVAL = "scheduled arrival"
    ACTUAL_ARRIVAL = "actual arrival"
    ARRIVAL_GATE = "arrival gate"


def load_flight_data(raw_data_dir: Path, is_gold_standard: bool=False) -> pd.DataFrame:
    """
    Loads flight data from supplied directory into a pandas DataFrame.

    Assumes a directory full of headerless tab separated txt files following the structure described in
    https://www.lunadong.com/fusionDataSets.htm (the structure given by the FlightData enum).

    NOTE: this data is not used in the current implementation of this repo. The flight data was considered earlier in
    the project, before the RTE data was deemed more suitable.

    :param raw_data_dir: the directory of txt files
    :param is_gold_standard: whether the text files are the gold standard (and thus do not have a source column)
    :return: a pandas data frame containing all the data in the supplied directory
    """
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
    """
    An enum of RTE data columns so column names are never typo-ed. Copied directly from RTE CSV.
    """
    ANNOTATOR = "Annotator"
    ITEM = "Item"
    CATEGORY = "Category"
    GOLD = "Gold"


def load_rte_data(raw_data_dir: Path) -> pd.DataFrame:
    """
    Loads RTE data from supplied directory into a pandas DataFrame.

    Assumes a directory containing one CSV of RTE data with a header that follows the structure described in
    https://slpl.science.uva.nl/CollectiveAnnotation/Data/readme.txt (the structure given by the RTEData enum).

    :param raw_data_dir: the directory containing the one CSV file of interest
    :return: a pandas data frame containing all the data in the supplied directory
    """
    file = next(raw_data_dir.rglob("*.csv"))
    return pd.read_csv(file, sep=',', header=0)
