from dataclasses import dataclass, field
from typing import Protocol
import numpy as np


@dataclass
class Prediction:
    label: str | None                 
    confidence: float | None = None
    boxes: list[tuple] | None = None 
    visuals: dict[str, np.ndarray] = field(default_factory=dict)
    time_ms: float = 0.0     