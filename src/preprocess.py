"""Pipeline determinístico de pré-processamento de imagem para inferência (RF03).

Projeto: Car Orientation Classifier (IFSC)
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.utils import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_inference_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Retorna o pipeline padrão de avaliação/inferência (RGB 224x224 + Normalização ImageNet)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def ensure_pil_rgb(image: Union[Image.Image, np.ndarray, str]) -> Image.Image:
    """Converte entrada (PIL, NumPy array ou caminho de arquivo) para PIL.Image em modo RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError(f"Tipo de imagem não suportado: {type(image)!r}")


def preprocess_image(
    image: Union[Image.Image, np.ndarray, str],
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Aplica pré-processamento completo e retorna tensor batch [1, 3, H, W]."""
    pil_rgb = ensure_pil_rgb(image)
    tensor = get_inference_transform(image_size)(pil_rgb)
    return tensor.unsqueeze(0)
