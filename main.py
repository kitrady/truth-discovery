from pathlib import Path

import numpy as np

from data.import_datasets import load_rte_data
from data.reshape_data import convert_rte_dataframe_to_ndarray, convert_rte_input_to_neg_to_pos_scale, \
    convert_rte_input_neutrals_to_zero
from data_helpers import calc_dataset_stats, calc_dataset_baseline_accuracy, cross_validation
from logistic_regression import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Exploring dataset
    rte_data = load_rte_data(Path("data/raw/rte_data"))
    print(calc_dataset_stats(rte_data))

    # Using ML models
    max_iter = 1000
    learning_rate = 0.3

    rte_input, rte_labels = convert_rte_dataframe_to_ndarray(rte_data)
    rte_input = convert_rte_input_to_neg_to_pos_scale(rte_input)
    rte_input_neutral = convert_rte_input_neutrals_to_zero(rte_input)

    baseline_accuracy = calc_dataset_baseline_accuracy(rte_input_neutral, rte_labels)
    print("Baseline accuracy:", baseline_accuracy)

    cross_validation_groups = cross_validation(rte_input_neutral, rte_labels, 20)

    model = LogisticRegression(max_iter=max_iter, learning_rate=learning_rate)

    num_iter_to_converge = model.fit(rte_input_neutral, rte_labels)
    rte_labels_hat = model.predict(rte_input_neutral)
    training_accuracy = accuracy_score(rte_labels, rte_labels_hat)
    print("Log reg accuracy (set neutral to constant approach):", training_accuracy)
    print("Used max iters:", num_iter_to_converge == max_iter)

    accuracies = []

    for split in cross_validation_groups:
        train_features, train_labels, test_features, test_labels = split
        num_iter = model.fit(train_features, train_labels)
        labels_hat = model.predict(test_features)
        accuracies.append(accuracy_score(test_labels, labels_hat))

    print("20 fold cross validation accuracy:", sum(accuracies) / len(accuracies))

"""
TODO
- add doc strings and stuff
- generally clean up repo
- update and complete all readmes
- write the report
- complete references for report
- double check report meets all requirements
"""


if __name__ == "__main__":
    main()