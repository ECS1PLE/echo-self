class PrepareData:
    def __init__(self, author_id: str | None = None):
        self.author_id = author_id
        self.__data: list[dict[str, str]] = []

    @property
    def get_data(self) -> list[dict[str, str]]:
        return self.__data.copy()

    def prepare_data(self, data: dict) -> None:
        self.__data = []

        for chat in data["chats"]["list"]:
            for message in chat["messages"]:
                if self.author_id is not None and message.get("from_id") != self.author_id:
                    continue
                text = message.get("text", "")

                if isinstance(text, list):
                    fragments = (part.get("text", "") if isinstance(part, dict) else part for part in text)
                    text = "".join(fragment for fragment in fragments if isinstance(fragment, str))
                if not isinstance(text, str):
                    continue

                if not text.strip():
                    continue

                self.__data.append({"text": text})
