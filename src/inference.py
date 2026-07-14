from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "ag_news_model"
LABEL_MAP = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


@dataclass(frozen=True)
class PredictionResult:
    label: str
    confidence: float
    label_id: int
    probabilities: dict[str, float]


@lru_cache(maxsize=1)
def load_model_bundle(model_dir: str | Path = MODEL_DIR) -> tuple[Any, Any, torch.device]:
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def predict_headline(text: str, model_dir: str | Path = MODEL_DIR) -> PredictionResult:
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Please enter a news headline or short article.")

    model, tokenizer, device = load_model_bundle(model_dir)
    encoded = tokenizer(
        cleaned_text,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probabilities_tensor = torch.softmax(logits, dim=-1).squeeze(0)

    probabilities = {
        LABEL_MAP[index]: float(probabilities_tensor[index].item())
        for index in range(len(LABEL_MAP))
    }
    label_id = int(torch.argmax(probabilities_tensor).item())
    label = LABEL_MAP[label_id]
    confidence = probabilities[label]

    return PredictionResult(
        label=label,
        confidence=confidence,
        label_id=label_id,
        probabilities=probabilities,
    )
