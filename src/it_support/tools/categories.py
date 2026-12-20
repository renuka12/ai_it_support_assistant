"""Ticket categories, priorities and statuses shared across tools and the agent."""

TICKET_CATEGORIES: tuple[str, ...] = (
    "vpn", "laptop", "email", "password", "network", "software", "printer", "access", "phone", "other",
)
TICKET_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "critical")
OPEN_STATUSES: tuple[str, ...] = ("open", "in_progress", "waiting_on_user", "pending_approval")
CLOSED_STATUSES: tuple[str, ...] = ("resolved", "closed")

# Keyword hints used by the offline (rule-based) parser to guess a category.
CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "vpn": ("vpn", "globalprotect", "remote access", "gateway"),
    "laptop": ("laptop", "computer", "notebook", "macbook", "thinkpad", "screen", "keyboard", "battery",
               "overheat", "boot", "won't turn on", "fan"),
    "email": ("email", "e-mail", "outlook", "mailbox", "calendar", "exchange"),
    "password": ("password", "locked out", "account locked", "unlock", "mfa", "okta", "authenticator",
                 "2fa", "login", "log in", "sign in"),
    "network": ("wifi", "wi-fi", "wireless", "internet", "ethernet", "network"),
    "software": ("install", "software", "licence", "license", "application", "teams", "dbeaver"),
    "printer": ("printer", "print", "scanner", "toner", "paper jam"),
    "access": ("access", "permission", "shared drive", "sharepoint", "folder", "onedrive"),
    "phone": ("phone", "mobile", "headset", "sim"),
}


def guess_category(text: str) -> str | None:
    """Guess which IT area a sentence is about (vpn, laptop, email, ...) by looking for keywords."""
    lowered = text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return category
    return None
