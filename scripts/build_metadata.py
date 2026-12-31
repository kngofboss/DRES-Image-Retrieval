
from database.metadata import scan_dataset

if __name__ == "__main__":

    result = scan_dataset()

    print("\nMETADATA BUILD COMPLETE")

    for key, value in result.items():
        print(f"{key}: {value}")
