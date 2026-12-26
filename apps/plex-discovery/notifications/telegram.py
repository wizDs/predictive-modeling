from config.settings import Settings
from notifications.webhook import post_json, split_message


def send_telegram(settings: Settings, subject: str, text: str, html: str) -> None:
    assert settings.telegram_bot_token and settings.telegram_chat_id
    url = f"https://api.telegram.org/bot{settings.telegram_bot_token.get_secret_value()}/sendMessage"
    for chunk in split_message(f"{subject}\n\n{text}", 4096):
        post_json("telegram", url, {"chat_id": settings.telegram_chat_id, "text": chunk})
