import numpy as np
import pandas as pd

from data.import_datasets import RTEData


def convert_rte_dataframe_to_ndarray(rte_dataframe: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Reshapes the supplied dataframe of RTE data to the expected formats and converts them to numpy arrays.

    Takes a dataframe of the raw RTE data and reshapes it in two different ways for logistic regression. The first makes
    each item an example and the categorizations from the non-expert annotators features. The second makes the gold
    standard categories into true labels. It then converts them to numpy arrays.

    NOTE: reshaping done to a copy of the dataframe – original dataframe is not altered.

    :param rte_dataframe: the dataframe of raw RTE data
    :return: a tuple of numpy arrays (input data and labels)
    """
    rte_dataframe_annotations = rte_dataframe.pivot(index=RTEData.ITEM, columns=RTEData.ANNOTATOR, values=RTEData.CATEGORY)

    rte_dataframe_gold = rte_dataframe[[RTEData.ITEM, RTEData.GOLD]].drop_duplicates()
    rte_dataframe_gold = rte_dataframe_gold.set_index(RTEData.ITEM).sort_index()

    return rte_dataframe_annotations.to_numpy(), rte_dataframe_gold.to_numpy()

def convert_rte_input_to_neg_to_pos_scale(rte_input: np.ndarray) -> np.ndarray:
    """
    Converts the values for the RTE categories from 0 and 1 to -1 and 1.

    Takes a numpy array of the RTE data to be used as input to logistic regression and makes the values that correspond
    to each category compatible with logistic regression (i.e. the original 0 and 1 category values becomes -1 and 1).

    NOTE: returns a copy of the ndarray – does not edit the original.

    :param rte_input: the ndarray of RTE data to be used as input to logistic regression
    :return: a ndarray of the RTE data that is now compatible with logistic regression
    """
    rte_input = rte_input.copy()
    rte_input[rte_input == 0] = -1
    return rte_input

def convert_rte_input_neutrals_to_zero(rte_input: np.ndarray) -> np.ndarray:
    """
    Converts the values for annotators that did not annotate a given item from Nan to zero.

    The reshaping of the raw RTE data into the format expected for logistic regression reveals that not every annotator
    annotated every item. This leaves Nan values in the ndarray of RTE data; replacing them with zeros make them act
    like N/A entries in the logistic regression.

    NOTE: returns a copy of the ndarray – does not edit the original.

    :param rte_input: the ndarray of RTE data to be used as input to logistic regression
    :return: a ndarray of the RTE data where a lack of annotations is represented by zeros
    """
    rte_input = rte_input.copy()
    rte_input[np.isnan(rte_input)] = 0
    return rte_input