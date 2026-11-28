import numpy as np
import pandas as pd
from data.import_datasets import RTEData


def convert_rte_dataframe_to_ndarray(rte_dataframe: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rte_dataframe_annotations = rte_dataframe.pivot(index=RTEData.ITEM, columns=RTEData.ANNOTATOR, values=RTEData.CATEGORY)

    rte_dataframe_gold = rte_dataframe[[RTEData.ITEM, RTEData.GOLD]].drop_duplicates()
    rte_dataframe_gold = rte_dataframe_gold.set_index(RTEData.ITEM).sort_index()

    return rte_dataframe_annotations.to_numpy(), rte_dataframe_gold.to_numpy()

def convert_rte_input_to_neg_to_pos_scale(rte_input: np.ndarray) -> np.ndarray:
    rte_input = rte_input.copy()
    rte_input[rte_input == 0] = -1
    return rte_input

def convert_rte_input_neutrals_to_zero(rte_input: np.ndarray) -> np.ndarray:
    rte_input = rte_input.copy()
    rte_input[np.isnan(rte_input)] = 0
    return rte_input