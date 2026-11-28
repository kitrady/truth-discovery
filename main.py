import numpy as np
from pathlib import Path
from data.import_datasets import load_rte_data, RTEData
from data.reshape_data import convert_rte_dataframe_to_ndarray, convert_rte_input_to_neg_to_pos_scale, \
    convert_rte_input_neutrals_to_zero
from logistic_regression import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    # Exploring dataset
    rte_data = load_rte_data(Path("data/raw/rte_data"))

    print("Ten randomly sampled rows of RTE data:")
    print(rte_data.sample(10).to_string())

    print("Number of unique annotators in dataset:", rte_data[RTEData.ANNOTATOR].nunique())
    print("Number of unique items in dataset:", rte_data[RTEData.ITEM].nunique())

    groups_by_item = rte_data.groupby(RTEData.ITEM)

    annotator_count_by_item = {}

    for item_name, group_dfs in groups_by_item:
        annotator_count_by_item[item_name] = group_dfs[RTEData.ANNOTATOR].nunique()

    print("Average number of annotators per item:", sum(annotator_count_by_item.values()) / len(annotator_count_by_item.values()))

    print("-----")


    # Using ML models
    rte_input, rte_labels = convert_rte_dataframe_to_ndarray(rte_data)
    rte_input = convert_rte_input_to_neg_to_pos_scale(rte_input)
    rte_input_neutral = convert_rte_input_neutrals_to_zero(rte_input)
    max_iter = 1000

    model = LogisticRegression(max_iter=max_iter, learning_rate=1e-1)
    num_iter_to_converge = model.fit(rte_input_neutral, rte_labels)
    rte_labels_hat = model.predict(rte_input_neutral)
    accuracy = accuracy_score(rte_labels, rte_labels_hat)
    print("Log reg accuracy (set neutral to constant approach):", accuracy)


if __name__ == "__main__":
    main()