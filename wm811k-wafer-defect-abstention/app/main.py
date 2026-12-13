import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ARTIFACTS_DIR = Path("artifacts")


class WaferCNN(nn.Module):
    def __init__(self, num_classes: int = 9):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(192 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        avg_p = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.fc(self.dropout(torch.cat([avg_p, max_p], dim=1)))


def _resize_nn(arr: np.ndarray, size: int = 64) -> np.ndarray:
    h, w = arr.shape
    r = np.round(np.linspace(0, h - 1, size)).astype(np.int32)
    c = np.round(np.linspace(0, w - 1, size)).astype(np.int32)
    return arr[r[:, None], c[None, :]].astype(np.uint8)


CLASSES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
    "Near-full", "Random", "Scratch", "none",
]

with open(ARTIFACTS_DIR / "calibration.json") as f:
    TEMPERATURE = float(json.load(f)["temperature"])
with open(ARTIFACTS_DIR / "abstention.json") as f:
    ABST_CFG = json.load(f)
ABST_METHOD = ABST_CFG["primary_method"]
ABST_THRESHOLD = float(ABST_CFG["primary_threshold"])

MODEL = WaferCNN(num_classes=len(CLASSES))
MODEL.load_state_dict(torch.load(ARTIFACTS_DIR / "model.pt", map_location="cpu", weights_only=True))
MODEL.eval()

app = FastAPI(title="WM-811K Wafer-Map Defect Classifier")


class PredictRequest(BaseModel):
    wafer_map: List[List[int]] = Field(..., description="2D array of {0: off-wafer, 1: pass, 2: fail}")


class PredictResponse(BaseModel):
    predicted_class: str
    probabilities: Dict[str, float]
    abstain: bool
    confidence_score: float
    abstention_method: str
    threshold: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "temperature": TEMPERATURE,
        "abstention_method": ABST_METHOD,
        "threshold": ABST_THRESHOLD,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    arr = np.asarray(req.wafer_map, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise HTTPException(status_code=400, detail="wafer_map must be a non-empty 2D array.")
    if not set(np.unique(arr).tolist()).issubset({0, 1, 2}):
        raise HTTPException(status_code=400, detail="wafer_map values must be in {0, 1, 2}.")

    resized = _resize_nn(arr, size=64)
    x = F.one_hot(torch.from_numpy(resized).long(), num_classes=3).permute(2, 0, 1).unsqueeze(0).float()

    with torch.no_grad():
        logits = MODEL(x)[0]
        scaled = logits / TEMPERATURE
        probs = torch.softmax(scaled, dim=0).numpy()
        msp = float(probs.max())
        neg_energy = float(TEMPERATURE * torch.logsumexp(scaled, dim=0).item())

    score = msp if ABST_METHOD == "max_softmax" else neg_energy
    abstain = bool(score < ABST_THRESHOLD)
    pred_idx = int(probs.argmax())

    return PredictResponse(
        predicted_class=CLASSES[pred_idx],
        probabilities={c: round(float(probs[i]), 6) for i, c in enumerate(CLASSES)},
        abstain=abstain,
        confidence_score=round(score, 6),
        abstention_method=ABST_METHOD,
        threshold=round(ABST_THRESHOLD, 6),
    )
