import argparse
import json
from pathlib import Path

from const import PATH_FILE, USER_ID
from services.prepare import PrepareData


SUPPLEMENT_PATH = Path(__file__).resolve().parent / "data" / "supplement.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка текстового датасета из экспорта Telegram.")
    parser.add_argument("--input", type=Path, default=Path(PATH_FILE))
    parser.add_argument("--output", type=Path, default=Path("data/dataset.json"))
    parser.add_argument("--own-only", action="store_true", help="Оставить сообщения USER_ID из const.py.")
    parser.add_argument("--no-supplement", action="store_true", help="Сохранить только сообщения из Telegram.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны указывать на разные файлы.")
    if args.output.resolve() == SUPPLEMENT_PATH:
        parser.error("--output должен указывать на отдельный файл от data/supplement.json.")

    with args.input.open(encoding="utf-8") as file:
        data = json.load(file)

    prepare_data = PrepareData(author_id=USER_ID if args.own_only else None)
    prepare_data.prepare_data(data)

    prepared_data = prepare_data.get_data

    if not prepared_data:
        parser.error("Текстовых сообщений не найдено. Проверьте экспорт и USER_ID при --own-only.")

    supplement_count = 0
    if not args.no_supplement:
        seen = {record["text"] for record in prepared_data}
        with SUPPLEMENT_PATH.open(encoding="utf-8") as file:
            for record in json.load(file):
                if record["text"] not in seen:
                    prepared_data.append(record)
                    seen.add(record["text"])
                    supplement_count += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            prepared_data,
            file,
            ensure_ascii=False,
            indent=4,
        )
    print(f"Сохранено сообщений: {len(prepared_data):,} (добавлено авторских: {supplement_count:,}) → {args.output}")


if __name__ == "__main__":
    main()
