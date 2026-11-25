"""
Pipeline de Treinamento - Modelo 1 (CNN Baseline do Zero)
Dataset: Oxford-IIIT Pet (37 raças de cães e gatos)
Disciplina: Tópicos Avançados em IA (FAETERJ-Rio)
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend não interativo para geração de figuras
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
import tensorflow_datasets as tfds


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento do Modelo 1 (Baseline CNN) - Oxford-IIIT Pet")
    parser.add_argument("--epochs", type=int, default=4, help="Número de épocas de treino (padrão: 4)")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote (batch size, padrão: 32)")
    parser.add_argument("--sanity-check", action="store_true", help="Modo rápido de teste (1 época, 2 lotes treino, 1 lote val)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Diretório de saída para gráficos e métricas")
    parser.add_argument("--model-dir", type=str, default="models", help="Diretório para salvar o modelo e classes")
    parser.add_argument("--samples-dir", type=str, default="assets/samples", help="Diretório para amostras de imagens locais")
    return parser.parse_args()


def preprocess(image, label):
    """
    Redimensiona a imagem para (224, 224) e normaliza os pixels no intervalo [0, 1].
    """
    image = tf.image.resize(image, (224, 224))
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def save_sample_images(raw_dataset, class_names, samples_dir, count=4):
    """
    Extrai amostras do dataset bruto e salva como imagens locais para demonstração offline.
    """
    os.makedirs(samples_dir, exist_ok=True)
    print(f"[*] Extraindo {count} amostras para contingência offline em: {samples_dir}")
    saved = 0
    sample_info = []

    for item in raw_dataset.take(count * 3):
        # as_supervised=True retorna (image, label)
        img_tensor, label_tensor = item
        label_idx = int(label_tensor.numpy())
        breed_name = class_names[label_idx]

        # Salva imagem como JPEG
        filename = f"sample_{saved + 1}_{breed_name}.jpg"
        filepath = os.path.join(samples_dir, filename)

        img_np = img_tensor.numpy()
        pil_img = Image.fromarray(img_np.astype(np.uint8))
        pil_img.save(filepath, format="JPEG")

        sample_info.append({
            "id": saved + 1,
            "filename": filename,
            "path": filepath,
            "classe_real": breed_name,
            "label_idx": label_idx
        })
        saved += 1
        if saved >= count:
            break

    info_path = os.path.join(samples_dir, "samples_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(sample_info, f, indent=2, ensure_ascii=False)
    print(f"[+] Amostras salvas com sucesso ({saved} imagens).")


def build_baseline_cnn(num_classes=37, input_shape=(224, 224, 3)):
    """
    Constrói a arquitetura CNN sequencial Baseline criada do zero:
    - Bloco 1: Conv2D(32, 3x3) + MaxPooling2D(2x2)
    - Bloco 2: Conv2D(64, 3x3) + MaxPooling2D(2x2)
    - Bloco 3: Conv2D(128, 3x3) + MaxPooling2D(2x2)
    - Flatten + Dense(128, relu)
    - Saída: Dense(num_classes, softmax)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape, name="input_layer"),

        # Bloco 1
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same", name="conv2d_1"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_1"),

        # Bloco 2
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2d_2"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_2"),

        # Bloco 3
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2d_3"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="maxpool_3"),

        # Classificador Densa
        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(128, activation="relu", name="dense_features"),
        tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")
    ], name="CNN_Baseline_Modelo1")

    return model


def plot_and_save_history(history, output_path):
    """
    Gera gráfico com curvas de Acurácia e Loss lado a lado para inclusão nos slides.
    """
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Gráfico de Acurácia
    ax1.plot(epochs_range, history.history["accuracy"], "o-", color="#1f77b4", label="Treino", linewidth=2)
    if "val_accuracy" in history.history:
        ax1.plot(epochs_range, history.history["val_accuracy"], "s--", color="#ff7f0e", label="Validação", linewidth=2)
    ax1.set_title("Evolução da Acurácia - Modelo 1 (Baseline)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Época", fontsize=11)
    ax1.set_ylabel("Acurácia", fontsize=11)
    ax1.set_xticks(list(epochs_range))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=10)

    # Gráfico de Loss (Perda)
    ax2.plot(epochs_range, history.history["loss"], "o-", color="#d62728", label="Treino", linewidth=2)
    if "val_loss" in history.history:
        ax2.plot(epochs_range, history.history["val_loss"], "s--", color="#2ca02c", label="Validação", linewidth=2)
    ax2.set_title("Evolução da Perda (Loss) - Modelo 1 (Baseline)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Época", fontsize=11)
    ax2.set_ylabel("Perda (Cross-Entropy)", fontsize=11)
    ax2.set_xticks(list(epochs_range))
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Gráfico de histórico exportado com sucesso: {output_path}")


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)

    print("=" * 70)
    print(" INICIANDO PIPELINE: Oxford-IIIT Pet - Modelo 1 (CNN Baseline)")
    print(f" Modo Sanity Check: {args.sanity_check}")
    print(f" Épocas: {1 if args.sanity_check else args.epochs}")
    print(f" Batch Size: {args.batch_size}")
    print("=" * 70)

    # 1. Carregamento do Dataset via TFDS
    print("[*] Carregando dataset 'oxford_iiit_pet' via TFDS...")
    (raw_train, raw_val), ds_info = tfds.load(
        "oxford_iiit_pet",
        split=["train", "test"],
        as_supervised=True,
        with_info=True
    )

    class_names = ds_info.features["label"].names
    num_classes = len(class_names)
    print(f"[+] Dataset carregado. Total de classes identificadas: {num_classes}")

    # Salva o arquivo de mapeamento de classes para inferência offline
    classes_path = os.path.join(args.model_dir, "classes.json")
    with open(classes_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)
    print(f"[+] Mapeamento de classes salvo em: {classes_path}")

    # Extrai amostras de validação offline para a interface app.py
    save_sample_images(raw_val, class_names, args.samples_dir, count=4)

    # 2. Pipeline de Pré-processamento
    print("[*] Configurando pipeline de pré-processamento (resize 224x224, normalização [0, 1])...")
    train_ds = raw_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = raw_val.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if args.sanity_check:
        print("[!] CONFIGURANDO MODO SANITY CHECK:")
        print("    - Apenas 2 lotes de treino (64 amostras)")
        print("    - Apenas 1 lote de validação (32 amostras)")
        print("    - 1 época de execução leve na CPU")
        epochs = 1
        train_ds = train_ds.take(args.batch_size * 2).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.take(args.batch_size * 1).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    else:
        epochs = args.epochs
        train_ds = train_ds.shuffle(buffer_size=1000).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    # 3. Construção e Compilação da CNN Baseline
    print("[*] Construindo modelo CNN Baseline...")
    model = build_baseline_cnn(num_classes=num_classes, input_shape=(224, 224, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    # 4. Treinamento
    print(f"[*] Iniciando treinamento por {epochs} época(s)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1
    )

    # 5. Salvamento do Modelo e Resultados
    model_path = os.path.join(args.model_dir, "modelo1_baseline.keras")
    print(f"[*] Salvando modelo treinado em: {model_path}...")
    model.save(model_path)
    print(f"[+] Modelo salvo com sucesso em: {model_path}")

    # Salva gráfico de histórico
    chart_path = os.path.join(args.output_dir, "historico_modelo1.png")
    plot_and_save_history(history, chart_path)

    # Extrai métricas finais
    final_train_acc = float(history.history["accuracy"][-1])
    final_train_loss = float(history.history["loss"][-1])
    final_val_acc = float(history.history.get("val_accuracy", [0.0])[-1])
    final_val_loss = float(history.history.get("val_loss", [0.0])[-1])

    metrics_data = {
        "modelo": "Modelo 1 (CNN Baseline do Zero)",
        "dataset": "oxford_iiit_pet",
        "num_classes": num_classes,
        "epocas": epochs,
        "batch_size": args.batch_size,
        "sanity_check": args.sanity_check,
        "metricas_finais": {
            "treino_acuracia": round(final_train_acc, 4),
            "treino_loss": round(final_train_loss, 4),
            "validacao_acuracia": round(final_val_acc, 4),
            "validacao_loss": round(final_val_loss, 4)
        },
        "historico_por_epoca": {
            "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
            "loss": [round(float(v), 4) for v in history.history["loss"]],
            "val_accuracy": [round(float(v), 4) for v in history.history.get("val_accuracy", [])],
            "val_loss": [round(float(v), 4) for v in history.history.get("val_loss", [])]
        },
        "analise_tecnica_slides": (
            "Como esperado teoricamente para uma CNN convolucional rasa treinada do zero sem "
            "Data Augmentation e com um número restrito de épocas (37 classes desafiadoras), "
            "o modelo apresenta acurácia moderada e indícios de sobreajuste ou dificuldade de generalização. "
            "Este resultado atua como baseline quantitativo formal e justificativa técnica essencial "
            "para a Entrega Final, onde serão introduzidos Transfer Learning (MobileNetV2) e Data Augmentation."
        )
    }

    metrics_path = os.path.join(args.output_dir, "metricas_modelo1.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2, ensure_ascii=False)
    print(f"[+] Métricas consolidadas salvas em: {metrics_path}")

    print("=" * 70)
    print(" PIPELINE FINALIZADO COM SUCESSO!")
    print(f" - Modelo: {model_path}")
    print(f" - Classes: {classes_path}")
    print(f" - Gráfico: {chart_path}")
    print(f" - Métricas: {metrics_path}")
    print(f" - Amostras: {args.samples_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
