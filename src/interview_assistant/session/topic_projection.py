"""Transport-independent projection of the current topic owner."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PublicTopic:
    topic_id: str
    label: str
    subtopic: str = ""
    relation_mode: str = ""
    source: str = ""
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.topic_id, str) or not 0 < len(self.topic_id) <= 128:
            raise ValueError("Invalid topic_id")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("Invalid topic label")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("Invalid topic confidence")
