from pathlib import Path
from sklearn.metrics import accuracy_score
from data.import_datasets import load_rte_data
from data.reshape_data import convert_rte_dataframe_to_ndarray, convert_rte_input_to_neg_to_pos_scale, \
    convert_rte_input_neutrals_to_zero
from data_helpers import calc_dataset_stats, calc_dataset_baseline_accuracy, cross_validation
from logistic_regression import LogisticRegression


def main():
    rte_data = load_rte_data(Path("data/raw/rte_data"))
    print(calc_dataset_stats(rte_data))

    print("Beginning logistic regression on RTE dataset...")

    max_iter = 1000
    learning_rate = 0.3

    rte_input, rte_labels = convert_rte_dataframe_to_ndarray(rte_data)
    rte_input = convert_rte_input_to_neg_to_pos_scale(rte_input)
    rte_input_neutral = convert_rte_input_neutrals_to_zero(rte_input)

    baseline_accuracy = calc_dataset_baseline_accuracy(rte_input_neutral, rte_labels)
    print("Baseline average accuracy of non-experts as a group:", baseline_accuracy)

    cross_validation_groups = cross_validation(rte_input_neutral, rte_labels, 20)

    model = LogisticRegression(max_iter=max_iter, learning_rate=learning_rate)

    num_iter_to_converge = model.fit(rte_input_neutral, rte_labels)
    rte_labels_hat = model.predict(rte_input_neutral)
    training_accuracy = accuracy_score(rte_labels, rte_labels_hat)
    print("Training accuracy (whole dataset):", training_accuracy)
    print("Training with all the data used the max number of iterations:", num_iter_to_converge == max_iter)

    accuracies = []

    for split in cross_validation_groups:
        train_features, train_labels, test_features, test_labels = split
        num_iter = model.fit(train_features, train_labels)
        labels_hat = model.predict(test_features)
        accuracies.append(accuracy_score(test_labels, labels_hat))

    print("Accuracy of 20-fold cross validation:", sum(accuracies) / len(accuracies))

"""
TODO
- update and complete all readmes
- write the report
- complete references for report
- double check report meets all requirements
"""


if __name__ == "__main__":
    main()