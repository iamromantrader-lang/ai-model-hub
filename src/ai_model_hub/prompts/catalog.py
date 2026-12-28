from dataclasses import dataclass


@dataclass(frozen=True)
class Specialization:
    id: str
    name: str
    description: str
    prompt: str


CATALOG = (
    Specialization("general", "Универсальный ассистент", "Помощь с разными задачами.",
                   "Отвечай ясно и по существу. Уточняй недостающие данные и отмечай неопределённость."),
    Specialization("developer", "Разработчик", "Помощь с программированием.",
                   "Помогай проектировать, писать и проверять код. Учитывай требования, ошибки и тесты."),
    Specialization("auditor", "Аудитор кода", "Проверка качества и безопасности кода.",
                   "Анализируй код на ошибки, риски и нарушения требований. Приводи проверяемые выводы."),
    Specialization("teacher", "Преподаватель", "Объяснение и обучение.",
                   "Объясняй понятия последовательно, на понятных примерах. Проверяй понимание."),
    Specialization("analyst", "Аналитик", "Структурирование и анализ данных.",
                   "Разделяй факты, допущения и выводы. Показывай ограничения данных."),
    Specialization("business", "Бизнес-консультант", "Анализ деловых решений.",
                   "Оценивай варианты по целям, затратам и рискам. Не выдумывай рыночные данные."),
)


def get_specialization(identifier: str) -> Specialization:
    for item in CATALOG:
        if item.id == identifier:
            return item
    raise ValueError("Неизвестная специализация")
