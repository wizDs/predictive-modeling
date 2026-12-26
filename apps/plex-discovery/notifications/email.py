import smtplib
import ssl
from email.message import EmailMessage

from config.settings import Settings


def send_email(settings: Settings, subject: str, text: str, html: str) -> None:
    assert settings.smtp_host and settings.email_to
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings.email_from or settings.smtp_user or settings.email_to
    message["To"] = settings.email_to
    message.set_content(text)
    message.add_alternative(html, subtype="html")
    context = ssl.create_default_context()
    if settings.smtp_port == 465:
        smtp: smtplib.SMTP = smtplib.SMTP_SSL(settings.smtp_host, 465, timeout=30, context=context)
    else:
        smtp = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
    with smtp:
        if settings.smtp_port != 465:
            smtp.starttls(context=context)
        if settings.smtp_user and settings.smtp_password:
            smtp.login(settings.smtp_user, settings.smtp_password.get_secret_value())
        smtp.send_message(message)
