from config.settings import Settings
from notifications.webhook import post_json, split_message


def send_discord(settings: Settings, subject: str, text: str, html: str) -> None:
    assert settings.discord_webhook_url
    url = settings.discord_webhook_url.get_secret_value()
    for chunk in split_message(f"**{subject}**\n\n{text}", 2000):
        post_json("discord", url, {"content": chunk})
