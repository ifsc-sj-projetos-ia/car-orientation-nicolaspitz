"""Aplicação Web Interativa (Gradio) — Car Orientation Classifier (IFSC).

Implementa os Requisitos Funcionais RF01 a RF06 e boas práticas de LGPD
(inferência 100% efêmera em RAM, sem persistência de imagens enviadas).

Execução local:
    python app.py
    python app.py --share
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
from PIL import Image

from src.inference import CarOrientationPredictor
from src.utils import CONFIDENCE_THRESHOLD

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_car_orientation.pth"
DEFAULT_EXAMPLES_DIR = BASE_DIR / "data" / "examples"


def discover_examples(examples_dir: Path) -> List[List[str]]:
    """Lista imagens de exemplo para teste rápido com 1 clique (RF06)."""
    if not examples_dir.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted(p for p in examples_dir.iterdir() if p.suffix.lower() in exts)
    return [[str(p)] for p in files]


def build_demo(
    model_path: Path = DEFAULT_MODEL_PATH,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> gr.Blocks:
    """Constrói a interface Gradio completa (RF01-RF06)."""
    predictor = CarOrientationPredictor(
        checkpoint_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    examples = discover_examples(examples_dir)

    def classify_vehicle(image: Image.Image | None) -> Tuple[Dict[str, float], str]:
        if image is None:
            return {}, "ℹ️ Envie uma imagem ou capture um frame pela webcam para iniciar."
        result = predictor.predict(image)
        return result.probabilities_pt, result.status_markdown

    with gr.Blocks(title="Car Orientation Classifier — IFSC") as demo:
        gr.Markdown(
            """
            # 🚗 Car Orientation Classifier — Visão Computacional (IFSC)
            Identificação automática da orientação espacial de automóveis (`Frente`, `Traseira`,
            `Lateral Esquerda` e `Lateral Direita`) utilizando **MobileNetV2 (Fine-Tuning)**.

            > 🔒 **Privacidade (LGPD):** As imagens enviadas ou capturadas pela webcam são processadas
            > exclusivamente em memória volátil (RAM) e descartadas após a resposta.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Imagem do Veículo (Upload JPG/PNG/WEBP ou Webcam)",
                    type="pil",
                    sources=["upload", "webcam"],
                    height=340,
                )
                with gr.Row():
                    submit_btn = gr.Button("🔍 Classificar Orientação", variant="primary")
                    clear_btn = gr.ClearButton(
                        components=[image_input],
                        value="🧹 Limpar",
                    )

            with gr.Column(scale=1):
                label_output = gr.Label(
                    label="Distribuição Probabilística (Softmax)",
                    num_top_classes=4,
                )
                status_output = gr.Markdown(
                    value="ℹ️ Aguardando imagem de entrada..."
                )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[image_input],
                outputs=[label_output, status_output],
                fn=classify_vehicle,
                label="📸 Galeria de Exemplos (Teste com 1 clique — RF06)",
                cache_examples=False,
            )

        gr.Markdown(
            f"""
            ---
            **Especificação Técnica:** Resolução `224x224` RGB | Modelo `{predictor.experiment_name}` |
            Limiar de Confiança (*Human-in-the-Loop*): **`{predictor.confidence_threshold * 100:.0f}%`** |
            Licença MIT — IFSC.
            """
        )

        submit_btn.click(
            fn=classify_vehicle,
            inputs=[image_input],
            outputs=[label_output, status_output],
        )
        clear_btn.click(
            fn=lambda: ({}, "ℹ️ Aguardando imagem de entrada..."),
            inputs=[],
            outputs=[label_output, status_output],
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Car Orientation Classifier Web App (Gradio)")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Caminho para o checkpoint .pth treinado.",
    )
    parser.add_argument(
        "--examples",
        type=Path,
        default=DEFAULT_EXAMPLES_DIR,
        help="Pasta com imagens de exemplo para teste rápido.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Porta local do servidor Gradio (padrão: 7860).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Gera um link público temporário Gradio para demonstração.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = build_demo(model_path=args.model, examples_dir=args.examples)
    app.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())
