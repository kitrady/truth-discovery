from pathlib import Path

def main():
    from data import import_datasets as impdata

    clean_flight_data = impdata.load_flight_data(Path("data/raw/clean_flight"))
    gold_standard_flight_data = impdata.load_flight_data(Path("data/raw/flight_truth"), True)

    print("Ten randomly sampled rows of clean flight data:")
    print(clean_flight_data.sample(10).to_string())
    print("-----")

    print("Ten randomly sampled rows of gold standard flight data:")
    print(gold_standard_flight_data.sample(10).to_string())
    print("-----")


if __name__ == "__main__":
    main()