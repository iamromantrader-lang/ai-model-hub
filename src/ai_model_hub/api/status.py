def http_status_message(status_code: int) -> str:
    if type(status_code) is not int or not 100 <= status_code <= 599:
        return "Ошибка ответа поставщика"

    descriptions = {
        400: "Некорректный запрос к поставщику",
        401: "Ошибка авторизации поставщика",
        402: "Требуется оплата или пополнение баланса",
        403: "Доступ запрещён",
        404: "Ресурс или модель не найдены",
        429: "Превышен лимит запросов",
    }
    description = descriptions.get(status_code)
    if description is None:
        description = "Ошибка сервера поставщика" if status_code >= 500 else "Ошибка ответа поставщика"
    return f"HTTP {status_code}: {description}"
