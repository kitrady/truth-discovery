from pathlib import Path
from data import import_datasets as imdt

def main():
    rte_data = imdt.load_rte_data(Path("data/raw/rte_data"))

    print("Ten randomly sampled rows of RTE data:")
    print(rte_data.sample(10).to_string())

    print("Number of unique annotators in dataset:", rte_data[imdt.RTEData.ANNOTATOR].nunique())
    print("Number of unique items in dataset:", rte_data[imdt.RTEData.ITEM].nunique())




if __name__ == "__main__":
    main()