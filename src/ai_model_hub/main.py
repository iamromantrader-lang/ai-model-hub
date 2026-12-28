from ai_model_hub.config import load_settings


def main() -> int:
    settings = load_settings()
    print(f"AI Model Hub. Режим: {settings.default_mode.value}")
    return 0
