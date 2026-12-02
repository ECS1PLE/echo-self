import argparse
import json
from pathlib import Path

from const import PATH_FILE, USER_ID
from services.prepare import PrepareData


def main() -> None:
    parser = argparse.ArgumentParser(description="Подготовка текстового датасета из экспорта Telegram.")
    parser.add_argument("--input", type=Path, default=Path(PATH_FILE))
    parser.add_argument("--output", type=Path, default=Path("data/dataset.json"))
    parser.add_argument("--own-only", action="store_true", help="Оставить сообщения USER_ID из const.py.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("--input и --output должны указывать на разные файлы.")

    with args.input.open(encoding="utf-8") as file:
        data = json.load(file)

    prepare_data = PrepareData(author_id=USER_ID if args.own_only else None)
    prepare_data.prepare_data(data)

    prepared_data = prepare_data.get_data

    if not prepared_data:
        parser.error("Текстовых сообщений не найдено. Проверьте экспорт и USER_ID при --own-only.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            prepared_data,
            file,
            ensure_ascii=False,
            indent=4,
        )
    print(f"Сохранено сообщений: {len(prepared_data):,} → {args.output}")


if __name__ == "__main__":
    main()
