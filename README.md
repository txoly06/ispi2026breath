# 🫁 ISPI 2026 - Detector de Doenças Respiratórias

> **Sistema de Inteligência Artificial para detecção de Pneumonia e Bronquite através de sons respiratórios**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![Flutter](https://img.shields.io/badge/Flutter-3.x-blue.svg)](https://flutter.dev)

---

## 📋 Índice

1. [Visão Geral](#-visão-geral)
2. [Arquitetura do Sistema](#-arquitetura-do-sistema)
3. [Dataset ICBHI](#-dataset-icbhi)
4. [Pipeline de Processamento](#-pipeline-de-processamento)
5. [Modelo de Machine Learning](#-modelo-de-machine-learning)
6. [Aplicativo Mobile](#-aplicativo-mobile)
7. [Estrutura de Arquivos](#-estrutura-de-arquivos)
8. [Como Executar](#-como-executar)
9. [Resultados](#-resultados)

---

## 🎯 Visão Geral

Este projeto utiliza **Deep Learning** para classificar sons respiratórios em três categorias:

| Classe | Descrição |
|--------|-----------|
| **Normal** | Som respiratório saudável |
| **Pneumonia** | Infecção pulmonar com padrões sonoros característicos |
| **Bronchitis** | Inflamação dos brônquios (bronquite crônica/DPOC) |

### Objetivo
Criar uma ferramenta acessível de triagem preliminar que pode ser usada em smartphones, especialmente útil em regiões com acesso limitado a profissionais de saúde.

---

## 🏗️ Arquitetura do Sistema

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   ÁUDIO (WAV)   │────▶│  PRÉ-PROCESSAM.  │────▶│  ESPECTROGRAMA  │
│  Sons respir.   │     │  Filtro/Norm.    │     │   Log-Mel       │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   RESULTADO     │◀────│   CLASSIFICAÇÃO  │◀────│   MobileNetV2   │
│  Normal/Doença  │     │    Softmax       │     │  Transfer Learn │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

O sistema opera em **3 fases**:

1. **Fase 1**: Pré-processamento de áudio → Espectrogramas
2. **Fase 2**: Treinamento do modelo de IA
3. **Fase 3**: Aplicativo mobile para inferência

---

## 📊 Dataset ICBHI

Utilizamos o **ICBHI Respiratory Sound Database**, um dataset de referência mundial para pesquisa em sons respiratórios.

### Estatísticas do Dataset

| Diagnóstico | Pacientes | Arquivos de Áudio |
|-------------|-----------|-------------------|
| COPD (→ Bronchitis) | 64 | ~1.586 |
| Healthy (→ Normal) | 28 | ~70 |
| Pneumonia | 6 | ~74 |
| URTI | 15 | 46 |
| Bronchiectasis | 7 | 32 |
| Bronchiolitis | 6 | 26 |

### Mapeamento de Classes

```python
# Para simplificar o modelo, agrupamos:
'COPD' → 'Bronchitis'    # DPOC inclui bronquite crônica
'Healthy' → 'Normal'      # Pacientes saudáveis
'Pneumonia' → 'Pneumonia' # Mantido
```

---

## 🔄 Pipeline de Processamento

### Arquivo: `audio_preprocessing.py`

Este script converte áudios brutos em dados prontos para ML.

#### Etapas do Processamento:

```
1. CARREGAMENTO
   └── Áudio WAV → Mono, 16kHz

2. NORMALIZAÇÃO DE DURAÇÃO
   └── Cortar/Preencher → 5 segundos fixos

3. FILTRAGEM (Butterworth Bandpass)
   └── Manter 100Hz - 4000Hz (faixa respiratória)

4. EXTRAÇÃO DE FEATURES
   └── Log-Mel Spectrogram (128 bandas Mel)

5. DIVISÃO DO DATASET
   └── 70% Treino | 15% Validação | 15% Teste
```

#### Configurações Técnicas:

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| Sample Rate | 16.000 Hz | Padrão para voz/sons médicos |
| Duração | 5 segundos | Captura ciclo respiratório completo |
| Filtro | 100-4000 Hz | Remove ruído, mantém frequências relevantes |
| Mel Bands | 128 | Alta resolução espectral |
| FFT Size | 2048 | Boa resolução tempo-frequência |

#### Output:
```
processed_data/
├── X_train.npy       # Features de treino (N, 128, 157, 1)
├── y_train.npy       # Labels de treino
├── X_validation.npy  # Features de validação
├── y_validation.npy  # Labels de validação
├── X_test.npy        # Features de teste
├── y_test.npy        # Labels de teste
└── class_names.npy   # ['Bronchitis', 'Normal', 'Pneumonia']
```

---

## 🧠 Modelo de Machine Learning

### Arquivo: `train_model.py`

Utilizamos **Transfer Learning** com a arquitetura **MobileNetV2**.

### Por que MobileNetV2?

1. **Leve**: ~3.4M parâmetros (ideal para mobile)
2. **Pré-treinado**: ImageNet fornece features visuais robustas
3. **Eficiente**: Inverted Residuals reduzem computação
4. **Preciso**: Estado da arte para classificação de imagens

### Arquitetura do Modelo:

```
                    ┌─────────────────────────────┐
                    │   INPUT (128, 157, 3)       │
                    │   Log-Mel Spectrogram RGB   │
                    └─────────────┬───────────────┘
                                  │
                    ┌─────────────▼───────────────┐
                    │   MobileNetV2 (congelado)   │
                    │   Pré-treinado ImageNet     │
                    │   - Inverted Residuals      │
                    │   - Depthwise Separable     │
                    └─────────────┬───────────────┘
                                  │
                    ┌─────────────▼───────────────┐
                    │   Global Average Pooling    │
                    └─────────────┬───────────────┘
                                  │
        ┌───────────────────────────────────────────────┐
        │                                               │
        ▼                                               ▼
┌───────────────┐                               ┌───────────────┐
│ Dense (256)   │──▶ BatchNorm ──▶ Dropout(0.4) │ Dense (128)   │
│ ReLU          │                               │ ReLU          │
└───────────────┘                               └───────┬───────┘
                                                        │
                                                        ▼
                                                ┌───────────────┐
                                                │ Dense (3)     │
                                                │ Softmax       │
                                                └───────────────┘
                                                        │
                                        ┌───────────────┼───────────────┐
                                        ▼               ▼               ▼
                                    Bronchitis      Normal        Pneumonia
```

### Técnicas de Treinamento:

| Técnica | Descrição |
|---------|-----------|
| **Transfer Learning** | Base MobileNetV2 congelada, treinar apenas top |
| **Data Augmentation** | Zoom ±10%, Shift horizontal ±10%, vertical ±5% |
| **Class Weights** | Compensar desbalanceamento de classes |
| **Early Stopping** | Parar se não melhorar em 8 épocas |
| **ReduceLROnPlateau** | Reduzir learning rate se estagnar |

### Hiperparâmetros:

```python
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.4
```

---

## 📱 Aplicativo Mobile

### Pasta: `respiratory_app/`

Aplicativo Flutter que permite gravação de áudio e classificação em tempo real.

### Estrutura:

```
respiratory_app/
├── lib/
│   ├── main.dart              # Ponto de entrada
│   ├── screens/
│   │   ├── home_screen.dart   # Tela principal
│   │   └── result_screen.dart # Exibição de resultados
│   ├── services/
│   │   ├── audio_service.dart # Gravação de áudio
│   │   ├── model_service.dart # Inferência TFLite
│   │   └── preprocessing.dart # Processamento no device
│   └── utils/
│       └── constants.dart     # Configurações
├── assets/
│   ├── model.tflite          # Modelo convertido
│   └── labels.txt            # Nomes das classes
└── pubspec.yaml              # Dependências
```

### Fluxo do App:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  GRAVAR      │───▶│  PROCESSAR   │───▶│  CLASSIFICAR │───▶│  EXIBIR      │
│  5 segundos  │    │  Spectrogram │    │  TFLite      │    │  Resultado   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

---

## 📁 Estrutura de Arquivos

```
ISPI2026/
│
├── 📊 DADOS
│   ├── ICBHI_final_database/     # Dataset original (1843 arquivos)
│   ├── data/                     # Organizado por diagnóstico
│   │   ├── Bronchitis/
│   │   ├── Normal/
│   │   ├── Pneumonia/
│   │   └── ...
│   ├── processed_data/           # Espectrogramas processados (.npy)
│   └── diagnostic.md             # Mapeamento paciente→diagnóstico
│
├── 🐍 SCRIPTS PYTHON
│   ├── audio_preprocessing.py    # Fase 1: Pré-processamento
│   ├── train_model.py            # Fase 2: Treinamento
│   ├── organize_dataset.py       # Organização do dataset
│   └── test_spectrogram.py       # Testes unitários
│
├── 🤖 MODELOS TREINADOS
│   ├── models/
│   │   ├── best_model.keras      # Modelo Keras (~14 MB)
│   │   ├── model.tflite          # Modelo mobile (~3 MB)
│   │   └── labels.txt            # Classes
│   ├── confusion_matrix.png      # Matriz de confusão
│   └── training_history.png      # Gráficos de treino
│
├── 📱 APP MOBILE
│   └── respiratory_app/          # Projeto Flutter
│
└── 📋 CONFIGURAÇÃO
    └── requirements.txt          # Dependências Python
```

---

## 🚀 Como Executar

### Pré-requisitos

```bash
# Python 3.10+
python --version

# Instalar dependências
pip install -r requirements.txt

# Flutter (para o app)
flutter --version
```

### Passo 1: Organizar Dataset

```bash
python organize_dataset.py
```

### Passo 2: Pré-processar Áudios

```bash
python audio_preprocessing.py
```

### Passo 3: Treinar Modelo

```bash
python train_model.py
```

### Passo 4: Executar App (opcional)

```bash
cd respiratory_app
flutter pub get
flutter run
```

---

## 📈 Resultados

### Métricas de Desempenho

Os resultados variam conforme o treinamento, mas tipicamente:

| Métrica | Valor Esperado |
|---------|----------------|
| **Accuracy** | ~85-95% |
| **Loss** | ~0.15-0.30 |

### Matriz de Confusão

![Matriz de Confusão](confusion_matrix.png)

### Curvas de Treinamento

![Histórico de Treino](training_history.png)

---

## 👥 Equipe

**Projeto Escolar ISPI 2026**

---

## 📚 Referências

1. **ICBHI Dataset**: Rocha, B. M., et al. (2019). "The ICBHI Respiratory Sound Database"
2. **MobileNetV2**: Sandler, M., et al. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
3. **Librosa**: McFee, B., et al. (2015). "librosa: Audio and Music Signal Analysis in Python"
4. **TensorFlow Lite**: Google (2023). "TensorFlow Lite for Mobile and Edge Devices"

---

## ⚠️ Aviso Legal

Este sistema é uma **ferramenta de triagem educacional** e **NÃO substitui diagnóstico médico profissional**. Sempre consulte um profissional de saúde qualificado para diagnóstico e tratamento de condições respiratórias.

---

## 📄 Licença

Este projeto foi desenvolvido para fins educacionais como parte do currículo ISPI 2026.

---

*Última atualização: Janeiro 2026*
