from ai_model_hub.config import load_settings
from ai_model_hub.services.provider_selection import parse_mode


def main() -> int:
    settings = load_settings()
    try:
        mode = parse_mode(input("Режим [Enter: thinking, normal]: "))
    except (ValueError, EOFError) as error:
        print(str(error) if isinstance(error, ValueError) else "Не получен выбор режима")
        return 2
    print(f"AI Model Hub. Режим: {mode.value}")
    return 0
