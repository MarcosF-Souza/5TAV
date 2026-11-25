# 🐾 Classificação de Raças de Cães e Gatos (Oxford-IIIT Pet)
## Entrega Parcial — Tópicos Avançados em Inteligência Artificial
**Instituição:** FAETERJ-Rio — 6º Período  
**Dataset:** `oxford_iiit_pet` (37 classes: 25 raças de cães e 12 raças de gatos)  
**Escopo da Entrega Parcial:** Construção, validação de pipeline e avaliação do **Modelo 1 (CNN Baseline criada do zero)**.

---

## 🎯 Objetivos Desta Etapa

1. **Pipeline de Ponta a Ponta:** Carregamento automático via `tensorflow_datasets`, pré-processamento padronizado (redimensionamento para `(224, 224)` e normalização para `[0, 1]`) e treinamento de rede convolucional sequencial.
2. **Modelo 1 (Baseline CNN do Zero):** Estabelecer um piso de desempenho experimental com arquitetura convolucional clássica sem Transfer Learning e sem Data Augmentation.
3. **Métricas e Evidências para Slides:** Geração automática dos gráficos de convergência de `accuracy` e `loss` (`outputs/historico_modelo1.png`) e resumo das métricas (`outputs/metricas_modelo1.json`).
4. **Demonstração 100% Offline:** Interface web interativa local (`app.py` via Gradio) com predição Top-3 e contingência com amostras locais (`assets/samples/`) sem dependência de internet no laboratório da faculdade.

---

## 🏗️ Arquitetura da CNN Baseline (Modelo 1)

O modelo sequencial foi desenhado com 3 blocos convolucionais balanceados para execução leve na CPU/GPU:

| Camada | Tipo | Filtros / Unidades | Kernel / Pool | Ativação | Formato de Saída |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `input_layer` | Input | - | - | - | `(224, 224, 3)` |
| `conv2d_1` | Conv2D | 32 | `(3, 3)` | ReLU | `(224, 224, 32)` |
| `maxpool_1` | MaxPooling2D | - | `(2, 2)` | - | `(112, 112, 32)` |
| `conv2d_2` | Conv2D | 64 | `(3, 3)` | ReLU | `(112, 112, 64)` |
| `maxpool_2` | MaxPooling2D | - | `(2, 2)` | - | `(56, 56, 64)` |
| `conv2d_3` | Conv2D | 128 | `(3, 3)` | ReLU | `(56, 56, 128)` |
| `maxpool_3` | MaxPooling2D | - | `(2, 2)` | - | `(28, 28, 128)` |
| `flatten` | Flatten | - | - | - | `(100352)` |
| `dense_features` | Dense | 128 | - | ReLU | `(128)` |
| `predictions` | Dense | 37 | - | Softmax | `(37)` |

- **Função de Perda:** `sparse_categorical_crossentropy`
- **Otimizador:** `Adam(learning_rate=0.001)`
- **Métrica Primária:** `accuracy`

---

## 📁 Estrutura de Diretórios

```plaintext
classificaRacas/
├── assets/
│   └── samples/                   # Amostras do dataset extraídas automaticamente para testes offline
├── models/
│   ├── modelo1_baseline.keras     # Modelo treinado salvo em formato nativo Keras
│   └── classes.json               # Mapeamento ordenado das 37 raças de cães e gatos
├── outputs/
│   ├── historico_modelo1.png      # Gráficos de Treino vs Validação (Accuracy e Loss) para slides
│   └── metricas_modelo1.json      # Resumo numérico quantitativo do treino
├── src/
│   ├── train.py                   # Pipeline completo de treino, avaliação e exportação de amostras
│   └── predict.py                 # Script utilitário para inferência via terminal (CLI)
├── app.py                         # Interface web local offline (Gradio)
├── requirements.txt               # Dependências do projeto
└── README.md                      # Documentação completa
```

---

## 🚀 Guia de Instalação e Execução

### 1. Criar e Ativar o Ambiente Virtual

No Linux (CachyOS / Ubuntu / Fedora):
```bash
python3 -m venv venv
source venv/bin/activate
```

No Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Instalar as Dependências

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Validação Rápida via Sanity Check (Recomendado na CPU)

A flag `--sanity-check` executa 1 época rápida com apenas 2 lotes de treino e 1 lote de validação, validando toda a esteira (downloads do TFDS, criação de diretórios, extração de amostras, compilação, salvamento do `.keras`, `.json` e `.png`) em poucos segundos sem travar a CPU:

```bash
python src/train.py --sanity-check
```

### 4. Treinamento Padrão da Entrega Parcial (3 a 5 épocas)

Para rodar o treinamento padrão de 4 épocas:
```bash
python src/train.py --epochs 4 --batch-size 32
```

### 5. Inferência via Terminal (CLI)

Para testar o modelo diretamente em uma imagem local:
```bash
python src/predict.py assets/samples/sample_1_leonberger.jpg
```

Saída esperada:
```plaintext
==================================================
 PREVISÃO - MODELO 1 (BASELINE CNN)
 (Nota: Predições sujeitas a erro - Modelo Baseline)
==================================================
  1º: Bengal                    ->  31.06%
  2º: Siamese                   ->  18.13%
  3º: Russian Blue              ->  16.65%
==================================================
```

### 6. Executar a Interface Web Local e Offline

Inicie o servidor Gradio local:
```bash
python app.py
```

Abra o navegador no endereço:
`http://127.0.0.1:7860`

**Recursos da Interface:**
- Upload direto de imagens de cães ou gatos.
- Clique rápido em amostras pré-carregadas (`assets/samples/`) sem precisar carregar arquivos manualmente.
- Visualização instantânea das **Top-3 Raças Previstas** com percentual de probabilidade.
- Banner explicativo de conformidade experimental do Modelo 1.
- Tratamento de erro caso o modelo ainda não tenha sido gerado.

---

## 📊 Análise Técnica para a Apresentação (Slides)

Ao término do treino, os artefatos em `outputs/` registram:
1. **Gráfico `outputs/historico_modelo1.png`:**
   - Evidencia a divergência natural entre treino e validação, ilustrando as dificuldades de aprender 37 classes complexas com apenas ~3.600 imagens de treino a partir de pesos inicializados aleatoriamente.
2. **Conexão com a Entrega Final:**
   - Os resultados deste Modelo 1 comprovam formalmente a necessidade de técnicas mais avançadas:
     - **Data Augmentation:** Para expandir a variabilidade de posições, iluminação e enquadramento.
     - **Transfer Learning (MobileNetV2):** Para aproveitar representações pré-treinadas na ImageNet, alcançando alta acurácia e capacidade de generalização na etapa definitiva.
