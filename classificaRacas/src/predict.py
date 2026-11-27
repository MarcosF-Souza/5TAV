"""
Script de Inferência via Linha de Comando (CLI)
Classificação de Raças de Cães (Oxford-IIIT Pet - 25 Classes)
"""

import os
import sys
import json
import argparse
import numpy as np
from PIL import Image
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Inferência CLI com Modelo 1 (Baseline CNN - 25 Raças de Cães)")
    parser.add_argument("image_path", type=str, help="Caminho para a imagem de cão a ser classificada")
    parser.add_argument("--model-path", type=str, default="models/modelo1_baseline.keras", help="Caminho do modelo .keras")
    parser.add_argument("--classes-path", type=str, default="models/classes.json", help="Caminho do arquivo classes.json")
    parser.add_argument("--top-k", type=int, default=3, help="Número de classes com maior probabilidade a exibir (padrão: 3)")
    return parser.parse_args()


def load_model_and_classes(model_path, classes_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Modelo não encontrado em '{model_path}'. "
            "Execute 'python src/train.py --sanity-check' para treiná-lo primeiro."
        )
    if not os.path.exists(classes_path):
        raise FileNotFoundError(
            f"Arquivo de classes não encontrado em '{classes_path}'. "
            "Execute 'python src/train.py --sanity-check' para gerá-lo."
        )

    model = tf.keras.models.load_model(model_path)
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = json.load(f)

    return model, classes


def preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_tensor = np.expand_dims(img_array, axis=0)
    return img_tensor


def predict(image_path, model, classes, top_k=3):
    input_tensor = preprocess_image(image_path)
    predictions = model.predict(input_tensor, verbose=0)[0]

    # Obter índices ordenados decrescentes
    top_indices = np.argsort(predictions)[::-1][:top_k]

    results = []
    for idx in top_indices:
        breed = classes[idx]
        confidence = float(predictions[idx]) * 100.0
        results.append((breed, confidence))

    return results


def main():
    args = parse_args()

    if not os.path.exists(args.image_path):
        print(f"[-] Erro: Imagem não encontrada em '{args.image_path}'", file=sys.stderr)
        sys.exit(1)

    try:
        model, classes = load_model_and_classes(args.model_path, args.classes_path)
    except Exception as e:
        print(f"[-] Erro ao carregar recursos: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Classificando imagem de cão: {args.image_path}")
    results = predict(args.image_path, model, classes, top_k=args.top_k)

    print("\n" + "=" * 50)
    print(" PREVISÃO - MODELO 1 (BASELINE CNN - 25 RAÇAS DE CÃES)")
    print(" (Nota: Predições sujeitas a erro - Modelo Baseline)")
    print("=" * 50)
    for rank, (breed, conf) in enumerate(results, 1):
        print(f"  {rank}º: {breed.replace('_', ' ').title():<25} -> {conf:6.2f}%")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
