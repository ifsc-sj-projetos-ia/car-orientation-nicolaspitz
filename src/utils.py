"""Utilitários compartilhados de reprodutibilidade e taxonomia de classes.

Projeto: Car Orientation Classifier (IFSC)
"""

from __future__ import annotations

import os
import random
from typing import Dict, List

import numpy as np

SEED: int = 42
IMAGE_SIZE: int = 224
CONFIDENCE_THRESHOLD: float = 0.65

# Ordem canônica das classes (compatível com ImageFolder do PyTorch em ordem alfabética)
CLASS_NAMES: List[str] = ["front", "left_side", "rear", "right_side"]

CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# Rótulos legíveis em Português para a interface Gradio e gráficos do relatório
CLASS_LABELS_PT: Dict[str, str] = {
    "front": "Frente",
    "left_side": "Lateral Esquerda",
    "rear": "Traseira",
    "right_side": "Lateral Direita",
}

# Estatísticas padrão ImageNet (obrigatórias para backbones pré-treinados como MobileNetV2)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def set_seed(seed: int = SEED) -> None:
    """Fixa todas as sementes pseudoaleatórias para garantir reprodutibilidade científica."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
