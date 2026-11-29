import numpy as np
import pandas as pd

from data.import_datasets import RTEData


def calc_dataset_stats(rte_data: pd.DataFrame) -> str:
    message = ""

    message += f"Ten randomly sampled rows of RTE data:\n{rte_data.sample(10).to_string()}\n"

    message += f"Number of unique annotators in dataset: {rte_data[RTEData.ANNOTATOR].nunique()}\n"
    message += f"Number of unique items in dataset: {rte_data[RTEData.ITEM].nunique()}\n"

    groups_by_item = rte_data.groupby(RTEData.ITEM)
    annotator_count_by_item = {}

    for item_name, group_dfs in groups_by_item:
        annotator_count_by_item[item_name] = group_dfs[RTEData.ANNOTATOR].nunique()

    avg_annotator_count_by_item = sum(annotator_count_by_item.values()) / len(annotator_count_by_item.values())

    message += f"Average number of annotators per item: {avg_annotator_count_by_item}\n"
    message += "-----\n"

    return message


def calc_dataset_baseline_accuracy(rte_input: np.ndarray, rte_labels: np.ndarray) -> float:
    avg_answers = np.sum(rte_input, axis=1, keepdims=True) / rte_input.shape[1]
    avg_answers[avg_answers > 0] = 1
    avg_answers[avg_answers <= 0] = 0 # this is the tiebreaking direction my code uses
    return np.sum(avg_answers == rte_labels) / len(rte_labels)

def cross_validation(features, labels, n_folds):
    """
    Copied from Kit Rady's HW 1 implementation

    Split the data into `n_folds` different groups for cross-validation.
        Split the features and labels into `n_folds` groups that divide the
        data as evenly as possible. Then for each group, return a tuple that
        treats that group as the test set and all other groups combine to make
        the training set. Note: does so deterministically.

    Args:
        features: an (N, K) matrix of N examples, each with K features
        labels: an (N, 1) array of N labels
        n_folds: the number of cross-validation groups

    Output:
        A list of tuples, where each tuple contains:
          (train_features, train_labels, test_features, test_labels)
    """

    assert features.shape[0] == labels.shape[0]

    if n_folds == 1:
        return [(features, labels, features, labels)]

    N = features.shape[0]
    group_size = int(N / n_folds)
    extra = N % n_folds

    group_sizes = np.full((1, n_folds), group_size)
    group_sizes[:, :extra] += 1

    cross_validation_sets = []

    for count in range(n_folds):
        size = group_sizes[0, count].item()
        left_bound = count * size
        right_bound = (count + 1) * size

        test_features = features[left_bound:right_bound, :]
        test_labels = labels[left_bound:right_bound, :]
        train_features = np.vstack((features[:left_bound, :], features[right_bound:, :]))
        train_labels = np.vstack((labels[:left_bound, :], labels[right_bound:, :]))

        cross_validation_sets.append((train_features, train_labels, test_features, test_labels))

    return cross_validation_sets
