from collections.abc import Callable

from ai_model_hub.config import Mode


class InputReader:
    def __init__(self, read: Callable[[str], str] | None = None):
        self.read = read or input

    def ask(self, prompt: str) -> str:
        return self.read(prompt).strip()

    def mode(self) -> Mode:
        value = self.ask("Модель [Enter/1: Claude, 2/normal: OpenAI]: ").lower()
        if value in ("", "1", "thinking"):
            return Mode.THINKING
        if value in ("2", "normal", "standard"):
            return Mode.NORMAL
        raise ValueError("Выберите 1 или 2")

    def message(self) -> str:
        first = self.ask("Вы (/help для команд): ")
        if first != "/multi":
            return first
        lines = []
        while True:
            line = self.read("... ")
            if line == "/end":
                return "\n".join(lines).strip()
            lines.append(line)
