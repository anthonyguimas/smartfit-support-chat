from enum import StrEnum


class Intent(StrEnum):
    """What the customer wants. Each intent is answered by one specialist agent."""

    GENERAL_SUPPORT = "general_support"
    PERSONAL_TRAINER = "personal_trainer"
    OFF_TOPIC = "off_topic"

    @property
    def label(self) -> str:
        return _LABELS[self]


_LABELS = {
    Intent.GENERAL_SUPPORT: "Atendimento geral",
    Intent.PERSONAL_TRAINER: "Personal trainer",
    Intent.OFF_TOPIC: "Assuntos fora do tema",
}

FALLBACK_INTENT = Intent.GENERAL_SUPPORT
