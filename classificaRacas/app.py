"""
Interface Web Local e Offline para Demonstração do Modelo 1 (Baseline CNN)
Dataset: Oxford-IIIT Pet (25 raças de cães)
Framework: Gradio
"""

import os
import sys
import glob
import json
import numpy as np
from PIL import Image
import gradio as gr
import tensorflow as tf

MODEL_PATH = "models/modelo1_baseline.keras"
CLASSES_PATH = "models/classes.json"
SAMPLES_DIR = "assets/samples"

# Variáveis globais para cache de modelo e classes
_model = None
_classes = None


def get_model_and_classes():
    global _model, _classes
    if _model is None or _classes is None:
        if os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH):
            _model = tf.keras.models.load_model(MODEL_PATH)
            with open(CLASSES_PATH, "r", encoding="utf-8") as f:
                _classes = json.load(f)
        else:
            return None, None
    return _model, _classes


def predict_breed(input_image):
    """
    Recebe uma imagem PIL, redimensiona para 224x224, normaliza e retorna as probabilidades.
    """
    if input_image is None:
        return None, "Por favor, selecione ou envie uma imagem."

    model, classes = get_model_and_classes()
    if model is None or classes is None:
        return None, (
            "⚠️ Modelo ou classes não encontrados! "
            "Execute primeiro o treinamento executando no terminal: `python src/train.py --sanity-check`"
        )

    # Pré-processamento
    img = input_image.convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_tensor = np.expand_dims(img_array, axis=0)

    # Predição
    probs = model.predict(img_tensor, verbose=0)[0]

    # Mapeamento com nomes legíveis (Ex: 'american_bulldog' -> 'American Bulldog')
    confidences = {
        classes[i].replace("_", " ").title(): float(probs[i])
        for i in range(len(classes))
    }

    # Top-1 raça para mensagem auxiliar
    top_idx = int(np.argmax(probs))
    top_name = classes[top_idx].replace("_", " ").title()
    top_score = float(probs[top_idx]) * 100.0

    status_text = (
        f"ℹ️ **Predição Principal:** {top_name} ({top_score:.1f}% de confiança)\n\n"
        f"*(Lembrete: Como este é o Modelo 1 Baseline sem Transfer Learning, as predições podem divergir.)*"
    )

    return confidences, status_text


def get_available_samples():
    """
    Busca imagens disponíveis no diretório de amostras locais para demonstração offline.
    """
    if not os.path.exists(SAMPLES_DIR):
        return []
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")
    samples = []
    for ext in extensions:
        samples.extend(glob.glob(os.path.join(SAMPLES_DIR, ext)))
    return sorted(samples)


def build_interface():
    sample_images = get_available_samples()
    model_loaded = os.path.exists(MODEL_PATH) and os.path.exists(CLASSES_PATH)

    custom_theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    )

    with gr.Blocks(title="Classificador de Raças Caninas - Oxford-IIIT Pet (Baseline)") as demo:
        gr.Markdown(
            """
            # 🐶 Classificador de Raças de Cachorros
            ### Projeto Acadêmico de Visão Computacional — Tópicos Avançados em IA (FAETERJ-Rio)
            """
        )

        gr.Markdown(
            """
            > ℹ️ **Banner Informativo:** *Modelo 1 (Baseline CNN — Treinamento Inicial): classificador exclusivo para as 25 raças de cães do Oxford-IIIT Pet. Predições sujeitas a erro, servindo como linha de base experimental.*
            """
        )

        if not model_loaded:
            gr.Warning(
                "Atenção: Os artefatos do modelo ('models/modelo1_baseline.keras') ainda não foram gerados. "
                "Execute no terminal: `python src/train.py --sanity-check` para validar o pipeline e habilitar a inferência."
            )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="📷 Envie uma foto de Cachorro",
                    sources=["upload", "clipboard"]
                )
                predict_btn = gr.Button("🔍 Classificar Imagem", variant="primary", size="lg")
                clear_btn = gr.ClearButton()

            with gr.Column(scale=1):
                label_output = gr.Label(
                    num_top_classes=3,
                    label="🏆 Top-3 Raças Caninas Previstas (% Confiança)"
                )
                info_output = gr.Markdown(
                    value="Envie uma imagem ou clique em um dos exemplos abaixo para visualizar as predições."
                )

        if sample_images:
            gr.Markdown("### 📂 Exemplos Locais de Cães Pré-Carregados (Contingência Offline)")
            examples_component = gr.Examples(
                examples=sample_images,
                inputs=image_input,
                label="Clique em uma amostra local de cão para testar imediatamente"
            )

        # Eventos
        predict_btn.click(
            fn=predict_breed,
            inputs=[image_input],
            outputs=[label_output, info_output]
        )
        image_input.change(
            fn=predict_breed,
            inputs=[image_input],
            outputs=[label_output, info_output]
        )
        clear_btn.add([image_input, label_output, info_output])

        gr.Markdown(
            """
            ---
            **Resumo do Modelo:** CNN desenvolvida do zero (3 blocos Convolução + MaxPool, camada Densa de 128 neurônios, Softmax com 25 saídas para raças caninas).
            Entrega Parcial / FAETERJ-Rio.
            """
        )

    return demo


if __name__ == "__main__":
    demo = build_interface()
    # Execução puramente local e offline
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=custom_theme
    )
