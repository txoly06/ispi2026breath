# 🫁 Detector de Doenças Respiratórias - ISPI 2026

Sistema de detecção automática de Pneumonia e Bronquite através de análise de sons respiratórios usando Inteligência Artificial.

## 📁 Estrutura do Projeto

```
ISPI2026/
├── scripts/                    # Scripts Python
│   ├── audio_preprocessing.py  # Pré-processamento de áudio
│   ├── train_model.py          # Treino v1
│   ├── train_enhanced.py       # Treino v2 (Focal Loss)
│   ├── organize_dataset.py     # Organização do dataset
│   └── test_spectrogram.py     # Testes de espectrograma
│
├── docs/                       # Documentação
│   ├── RELATORIO_PROJETO.md    # Relatório acadêmico completo
│   ├── DEFESA_TECNICA.md       # Documento de defesa técnica
│   ├── diagnostic.md           # Diagnóstico do sistema
│   └── enunciado_projeto.pdf   # Enunciado original
│
├── outputs/                    # Saídas do treinamento
│   ├── graphs/                 # Gráficos (confusion matrix, history)
│   ├── models/                 # Modelos exportados
│   └── ISPI2026-*.apk         # APK Android
│
├── datasets/                   # Datasets
│   ├── icbhi/                  # ICBHI Respiratory Sound Database
│   └── coughvid/               # COUGHVID (opcional)
│
├── models/                     # Modelos treinados (original)
│   ├── model_v2.tflite        # Modelo para mobile (85% acc)
│   ├── labels.txt             # Classes: Bronchitis, Normal, Pneumonia
│   └── best_model_*.keras     # Modelos Keras
│
├── processed_data/             # Dados pré-processados
│   ├── X_train.npy            # Features de treino
│   ├── y_train.npy            # Labels de treino
│   └── spectrograms_preview/  # Visualizações
│
├── respiratory_app/            # Aplicação Flutter (Android)
│   ├── lib/                   # Código Dart
│   ├── assets/                # Modelo TFLite embarcado
│   └── android/               # Configuração Android
│
├── venv_tf/                    # Ambiente virtual Python
├── requirements.txt            # Dependências Python
└── README.md                   # Este arquivo
```

## 🚀 Como Usar

### 1. Treinar Modelo
```bash
source venv_tf/bin/activate
python scripts/audio_preprocessing.py
python scripts/train_enhanced.py
```

### 2. Compilar App Android
```bash
cd respiratory_app
flutter build apk --debug
```

### 3. Instalar no Celular
```bash
adb install outputs/ISPI2026-Respiratory-Detector.apk
```

## 📊 Resultados

| Métrica | Valor |
|---------|-------|
| **Acurácia** | 85.14% |
| **Classes** | Bronchitis, Normal, Pneumonia |
| **Modelo** | MobileNetV2 + Focal Loss |
| **Tamanho TFLite** | 2.74 MB |

## 📚 Documentação

- [Relatório do Projeto](docs/RELATORIO_PROJETO.md)
- [Defesa Técnica](docs/DEFESA_TECNICA.md)

## 🔗 Links

- **Repositório:** https://github.com/txoly06/ispi2026breath.git
- **Dataset:** ICBHI Respiratory Sound Database

---
**ISPI - Instituto Superior Politécnico | Engenharia do Conhecimento | 2025/2026**
