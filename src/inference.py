"""Módulo de arquitetura e inferência probabilística (RF04, RF05, RNF01).

Projeto: Car Orientation Classifier (IFSC)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from src.preprocess import preprocess_image
from src.utils import CLASS_LABELS_PT, CLASS_NAMES, CONFIDENCE_THRESHOLD, IMAGE_SIZE


class CarOrientationMobileNet(nn.Module):
    """MobileNetV2 compatível com checkpoints 'standard_gap' (1x1) e 'spatial_1x2'."""

    def __init__(
        self,
        num_classes: int = 4,
        head_type: str = "standard_gap",
        unfreeze_from_block: int | None = None,
        dropout: float = 0.25,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.head_type = head_type
        self.unfreeze_from_block = unfreeze_from_block

        if head_type == "spatial_1x2":
            self.pool = nn.AdaptiveAvgPool2d((1, 2))
            in_features = 1280 * 2
        elif head_type == "standard_gap":
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            in_features = 1280
        else:
            raise ValueError(f"head_type desconhecido: {head_type}")

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


@dataclass
class PredictionResult:
    """Resultado estruturado de uma inferência de orientação veicular."""

    predicted_class: str
    predicted_label_pt: str
    confidence: float
    probabilities_pt: Dict[str, float]
    is_low_confidence: bool
    latency_ms: float
    ocr_ready: bool
    status_markdown: str


class CarOrientationPredictor:
    """Carrega o checkpoint treinado e executa inferência stateless em CPU/GPU."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Arquivo de pesos não encontrado em '{self.checkpoint_path}'. "
                "Baixe 'best_car_orientation.pth' do Google Drive para a pasta models/."
            )

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        self.class_names: List[str] = checkpoint.get("class_names", CLASS_NAMES)
        self.confidence_threshold: float = float(
            checkpoint.get("confidence_threshold", confidence_threshold)
        )
        self.experiment_name: str = checkpoint.get("experiment", "MobileNetV2 Fine-Tuned")

        ctor_kwargs = checkpoint.get(
            "ctor_kwargs",
            {
                "num_classes": len(self.class_names),
                "head_type": "standard_gap",
                "dropout": 0.25,
            },
        )
        self.model = CarOrientationMobileNet(**ctor_kwargs, pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(self, image: Union[Image.Image, np.ndarray, str]) -> PredictionResult:
        """Executa pré-processamento, inferência Softmax e regra de limiar de confiança."""
        t0 = time.perf_counter()
        input_tensor = preprocess_image(image, image_size=IMAGE_SIZE).to(self.device)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        best_idx = int(np.argmax(probs))
        best_class = self.class_names[best_idx]
        best_label_pt = CLASS_LABELS_PT.get(best_class, best_class)
        best_conf = float(probs[best_idx])

        probs_pt = {
            CLASS_LABELS_PT.get(cls_name, cls_name): float(probs[i])
            for i, cls_name in enumerate(self.class_names)
        }

        is_low_conf = best_conf < self.confidence_threshold
        ocr_ready = (not is_low_conf) and (best_class in {"front", "rear"})

        if is_low_conf:
            status_md = (
                f"### ⚠️ Baixa Confiança / Ângulo Ambíguo ({best_conf * 100:.1f}%)\n"
                f"- **Predição provisória:** `{best_label_pt}` (abaixo do limiar de "
                f"**{self.confidence_threshold * 100:.0f}%**)\n"
                f"- **Ação recomendada (*Human-in-the-Loop*):** Revisão humana ou nova captura em ângulo mais claro.\n"
                f"- **Tempo de inferência:** `{latency_ms:.1f} ms` ({self.device.type.upper()})"
            )
        else:
            ocr_badge = (
                "✅ **Placa potencialmente visível** — apto para acionar pipeline de OCR/ALPR."
                if ocr_ready
                else "ℹ️ **Vista lateral** — placa não visível (OCR dispensado nesta câmera)."
            )
            status_md = (
                f"### ✅ Classificação Confirmada: `{best_label_pt}` ({best_conf * 100:.1f}%)\n"
                f"- **Triagem Operacional:** {ocr_badge}\n"
                f"- **Modelo:** `{self.experiment_name}`\n"
                f"- **Tempo de inferência:** `{latency_ms:.1f} ms` ({self.device.type.upper()})"
            )

        return PredictionResult(
            predicted_class=best_class,
            predicted_label_pt=best_label_pt,
            confidence=best_conf,
            probabilities_pt=probs_pt,
            is_low_confidence=is_low_conf,
            latency_ms=latency_ms,
            ocr_ready=ocr_ready,
            status_markdown=status_md,
        )
