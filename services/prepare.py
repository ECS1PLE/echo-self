import json
from pathlib import Path

from const import PATH_FILE

class PrepareData:
    def __init__(self):
        self.__data: list[dict[str, str]] = []

    @property
    def get_data(self) -> list[dict[str, str]]:
        return self.__data.copy()

    def prepare_data(self, data: dict) -> None:
        self.__data = []

        for chat in data["chats"]["list"]:
            for message in chat["messages"]:
                if message.get("from_id") != "user1217005298":
                    continue
                text = message.get("text", "")

                if not isinstance(text, str):
                    continue


                if not text.strip():
                    continue

                self.__data.append({"text": text})