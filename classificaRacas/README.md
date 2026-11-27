# 🐶 Classificação de Raças de Cachorros (Oxford-IIIT Pet)
## Entrega Parcial — Tópicos Avançados em Inteligência Artificial
**Instituição:** FAETERJ-Rio — 6º Período  
**Dataset:** `oxford_iiit_pet` (25 classes exclusivas de raças de cães filtradas a partir do dataset original)  
**Escopo da Entrega Parcial:** Construção, validação de pipeline e avaliação do **Modelo 1 (CNN Baseline criada do zero)** com filtro para cães e remapeamento de rótulos (`0..24`).

---

## 🎯 Objetivos Desta Etapa

1. **Pipeline de Ponta a Ponta:** Carregamento automático via `tensorflow_datasets`, filtragem estrita de espécie (`species == 1` para cães), remapeamento de rótulos para índices contíguos (`0` a `24`) via `tf.lookup.StaticHashTable`, pré-processamento padronizado (redimensionamento para `(224, 224)` e normalização para `[0, 1]`) e treinamento de rede convolucional sequencial.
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
| `predictions` | Dense | 25 | - | Softmax | `(25)` |

- **Função de Perda:** `sparse_categorical_crossentropy`
- **Otimizador:** `Adam(learning_rate=0.001)`
- **Métrica Primária:** `accuracy`

---

## 📁 Estrutura de Diretórios

```plaintext
classificaRacas/
├── assets/
│   └── samples/                   # Amostras exclusivas de cães para contingência offline
├── models/
│   ├── modelo1_baseline.keras     # Modelo treinado salvo em formato nativo Keras (25 classes)
│   └── classes.json               # Mapeamento ordenado das 25 raças de cães (índices 0 a 24)
├── outputs/
│   ├── historico_modelo1.png      # Gráficos de Treino vs Validação (Accuracy e Loss) para slides
│   └── metricas_modelo1.json      # Resumo numérico quantitativo do treino
├── src/
│   ├── train.py                   # Pipeline completo de filtro, remapeamento, treino e exportação
│   └── predict.py                 # Script utilitário para inferência via terminal (CLI)
├── app.py                         # Interface web local offline (Gradio) exclusiva para cães
├── requirements.txt               # Dependências do projeto
└── README.md                      # Documentação completa
```

---

## 🏷️ As 25 Raças de Cães e Remapeamento de Rótulos

Os rótulos originais das 37 classes do `oxford_iiit_pet` intercalavam gatos e cães. As 12 raças de gatos foram removidas e as 25 raças caninas foram remapeadas contiguamente para `0..24`:

| Novo Índice (`0..24`) | ID Original TFDS | Nome da Raça Canina |
| :---: | :---: | :--- |
| `0` | 1 | `american_bulldog` |
| `1` | 2 | `american_pit_bull_terrier` |
| `2` | 3 | `basset_hound` |
| `3` | 4 | `beagle` |
| `4` | 8 | `boxer` |
| `5` | 10 | `chihuahua` |
| `6` | 12 | `english_cocker_spaniel` |
| `7` | 13 | `english_setter` |
| `8` | 14 | `german_shorthaired` |
| `9` | 15 | `great_pyrenees` |
| `10` | 16 | `havanese` |
| `11` | 17 | `japanese_chin` |
| `12` | 18 | `keeshond` |
| `13` | 19 | `leonberger` |
| `14` | 21 | `miniature_pinscher` |
| `15` | 22 | `newfoundland` |
| `16` | 24 | `pomeranian` |
| `17` | 25 | `pug` |
| `18` | 28 | `saint_bernard` |
| `19` | 29 | `samoyed` |
| `20` | 30 | `scottish_terrier` |
| `21` | 31 | `shiba_inu` |
| `22` | 34 | `staffordshire_bull_terrier` |
| `23` | 35 | `wheaten_terrier` |
| `24` | 36 | `yorkshire_terrier` |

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

A flag `--sanity-check` executa 1 época rápida com apenas 2 lotes de treino e 1 lote de validação, validando toda a esteira (filtragem de espécie, remapeamento de rótulos `0..24`, extração de amostras caninas, compilação com 25 saídas, salvamento do `.keras`, `.json` e `.png`) em poucos segundos sem travar a CPU:

```bash
python src/train.py --sanity-check
```

### 4. Treinamento Padrão da Entrega Parcial (3 a 5 épocas)

Para rodar o treinamento padrão de 4 épocas nas 25 raças de cães:
```bash
python src/train.py --epochs 4 --batch-size 32
```

### 5. Inferência via Terminal (CLI)

Para testar o modelo diretamente em uma imagem local de cão:
```bash
python src/predict.py assets/samples/sample_1_leonberger.jpg
```

Saída esperada:
```plaintext
==================================================
 PREVISÃO - MODELO 1 (BASELINE CNN - 25 RAÇAS DE CÃES)
 (Nota: Predições sujeitas a erro - Modelo Baseline)
==================================================
  1º: Leonberger                ->  28.40%
  2º: Saint Bernard             ->  19.12%
  3º: Newfoundland              ->  15.03%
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
- Upload direto de fotos de cachorros.
- Clique rápido em amostras pré-carregadas de cães (`assets/samples/`) sem precisar carregar arquivos manualmente.
- Visualização instantânea das **Top-3 Raças Caninas Previstas** com percentual de probabilidade.
- Banner explicativo de conformidade experimental do Modelo 1 (25 classes).
- Tratamento de erro caso o modelo ainda não tenha sido gerado.

---

## 📊 Análise Técnica para a Apresentação (Slides)

Ao término do treino, os artefatos em `outputs/` registram:
1. **Gráfico `outputs/historico_modelo1.png`:**
   - Evidencia a convergência e a divergência natural entre treino e validação, ilustrando as dificuldades de aprender 25 classes complexas de cães com modelo sequencial raso treinado do zero.
2. **Conexão com a Entrega Final:**
   - Os resultados deste Modelo 1 comprovam formalmente a necessidade de técnicas mais avançadas:
     - **Data Augmentation:** Para expandir a variabilidade de posições, iluminação e enquadramento das raças caninas.
     - **Transfer Learning (MobileNetV2):** Para aproveitar representações pré-treinadas na ImageNet, alcançando alta acurácia e capacidade de generalização na etapa definitiva.
