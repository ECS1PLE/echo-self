import json

from const import PATH_FILE
from services.prepare import PrepareData


def main():
    with open(PATH_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    prepare_data = PrepareData()
    prepare_data.prepare_data(data)

    prepared_data = prepare_data.get_data

    with open("data/dataset.json", "w", encoding="utf-8") as file:
        json.dump(
            prepared_data,
            file,
            ensure_ascii=False,
            indent=4,
        )


if __name__ == "__main__":
    main()