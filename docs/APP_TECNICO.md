# Documentação Técnica: Aplicativo Flutter
**Projeto: Detector de Doenças Respiratórias - ISPI 2026**

---

## 1. Visão Geral da Arquitetura

O aplicativo móvel executa **toda a inferência localmente**, sem necessidade de internet. O fluxo completo é:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           FLUTTER APP                                        │
│                                                                              │
│  ┌──────────────┐    ┌──────────────────┐    ┌────────────────────┐         │
│  │  GRAVAÇÃO    │───▶│ PRÉ-PROCESSAMENTO│───▶│  INFERÊNCIA TFLite │         │
│  │  (5 seg WAV) │    │  (Log-Mel Spec)   │    │  (MobileNetV2)     │         │
│  └──────────────┘    └──────────────────┘    └──────────┬─────────┘         │
│         │                     │                         │                   │
│         ▼                     ▼                         ▼                   │
│   AudioService.dart   AudioPreprocessor.dart     TfliteService.dart         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │   RESULTADO      │
                          │ Bronchitis: 45%  │
                          │ Normal: 30%      │
                          │ Pneumonia: 25%   │
                          └──────────────────┘
```

---

## 2. Estrutura de Arquivos

```
respiratory_app/lib/
├── main.dart                  # Ponto de entrada
├── screens/
│   ├── home_screen.dart       # Tela principal (botão de gravar)
│   └── result_screen.dart     # Tela de resultados
├── services/
│   ├── audio_service.dart     # Gravação de áudio (WAV 16kHz)
│   ├── audio_preprocessor.dart # DSP em Dart puro (FFT, Mel)
│   └── tflite_service.dart    # Carrega e roda o modelo TFLite
└── utils/
    └── constants.dart         # Constantes globais
```

---

## 3. Constantes Globais (`constants.dart`)

Todas as configurações críticas estão centralizadas:

| Constante | Valor | Descrição |
|-----------|-------|-----------|
| `sampleRate` | 16000 | Taxa de amostragem (Hz) |
| `audioDuration` | 5.0 | Duração da gravação (segundos) |
| `numSamples` | 80000 | Amostras totais (5s × 16kHz) |
| `nMels` | 128 | Número de bandas Mel |
| `nFft` | 2048 | Tamanho da FFT |
| `hopLength` | 512 | Deslocamento entre janelas |
| `numTimeFrames` | 157 | Frames temporais resultantes |
| `inputChannels` | 3 | Canais RGB para a rede |

---

## 4. Serviço de Pré-processamento (`audio_preprocessor.dart`)

### 4.1. O que faz?
Replica a lógica do **Librosa (Python)** em **Dart puro**, convertendo um arquivo WAV em um Log-Mel Spectrogram.

### 4.2. Pipeline de Processamento

```
┌────────────────────────────────────────────────────────────────┐
│ 1. LEITURA DO WAV                                              │
│    - Carrega bytes do arquivo                                  │
│    - Converte Int16 → Float [-1.0, 1.0]                       │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. NORMALIZAÇÃO DE DURAÇÃO                                      │
│    - Corta ou faz padding para 80.000 amostras (5 segundos)    │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. STFT (Short-Time Fourier Transform)                         │
│    - Janela de Hann (2048 pontos)                              │
│    - Hop de 512 amostras                                       │
│    - Center Padding (igual ao Librosa)                         │
│    - FFT via biblioteca 'fftea'                                │
│    - Resultado: 157 frames × 1025 bins de frequência           │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. MEL FILTERBANK                                               │
│    - 128 filtros triangulares                                  │
│    - Escala Mel (aproximação logarítmica da audição humana)    │
│    - Normalização Slaney (igual ao Librosa)                    │
│    - Multiplicação: (Magnitude^2) × Filterbank                 │
│    - Resultado: 128 × 157                                      │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 5. CONVERSÃO PARA dB                                           │
│    - Fórmula: 10 × log₁₀(power / ref)                         │
│    - Normalização relativa ao pico                             │
│    - Clipping em -80 dB (top_db)                              │
│    - Resultado: Matriz [128, 157] em dB                        │
└────────────────────────────────────────────────────────────────┘
```

### 4.3. Destaques Técnicos

**Janela de Hann Periódica:**
```dart
0.5 * (1 - cos(2π × i / N))
```
Suaviza as bordas do frame de áudio para evitar artefatos de borda na FFT.

**Mel Filterbank:**
- Converte frequência linear (Hz) para escala Mel (perceptual).
- Fórmula: `mel = 2595 × log₁₀(1 + f/700)`
- 128 filtros triangulares espaçados uniformemente na escala Mel.

---

## 5. Serviço TFLite (`tflite_service.dart`)

### 5.1. O que faz?
Carrega o modelo treinado (.tflite) e executa a classificação.

### 5.2. Fluxo de Inferência

```
┌────────────────────────────────────────────────────────────────┐
│ 1. INICIALIZAÇÃO                                                │
│    - Carrega modelo de assets/model/model.tflite               │
│    - Carrega labels de assets/model/labels.txt                 │
│    - Verifica shape: Input [1, 128, 157, 3]                    │
│                      Output [1, 3]                              │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. PRÉ-PROCESSAMENTO (AudioPreprocessor)                       │
│    - Converte WAV → Log-Mel Spectrogram [128, 157]             │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. VERIFICAÇÃO DE SILÊNCIO                                      │
│    - Calcula variância do espectrograma                        │
│    - Se variância < 30: rejeitado como "silêncio"              │
│    - Retorna "Normal" com baixa confiança                      │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. PREPARAÇÃO DO TENSOR INPUT                                   │
│    - Encontra min/max do espectrograma                         │
│    - Normaliza para [-1, 1]                                    │
│    - Replica para 3 canais (RGB)                               │
│    - Shape final: [1, 128, 157, 3]                             │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 5. INFERÊNCIA                                                   │
│    - interpreter.run(input, output)                            │
│    - Output: [1, 3] → Probabilidades                           │
└────────────────────────────────────┬───────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────┐
│ 6. RESULTADO                                                    │
│    - Mapeia índices para labels                                │
│    - Retorna Map<String, double>                               │
│    - Ex: {'Bronchitis': 0.45, 'Normal': 0.30, 'Pneumonia': 0.25}│
└────────────────────────────────────────────────────────────────┘
```

### 5.3. Detecção de Silêncio

**Problema:** Se o usuário gravar silêncio (microfone coberto, ambiente muito quieto), o espectrograma será uniforme e o modelo pode dar falsos positivos.

**Solução:** Calcular a **variância** do espectrograma:
- Silêncio → Variância ≈ 0
- Áudio real → Variância > 30

Se a variância for muito baixa, o app retorna "Normal" com baixa confiança em vez de rodar a inferência.

---

## 6. Tela Principal (`home_screen.dart`)

### 6.1. Componentes

| Componente | Função |
|------------|--------|
| **GestureDetector** | Detecta toque longo para gravar |
| **CircularProgressIndicator** | Mostra progresso da gravação (5s) |
| **Botão Animado** | Muda de cor (azul → vermelho) durante gravação |
| **Status Text** | Mensagens de feedback ao usuário |

### 6.2. Fluxo de Interação

```
   Usuário toca e segura               Usuário solta
          │                                  │
          ▼                                  ▼
   _startRecording()              _stopRecordingAndProcess()
          │                                  │
          ├── AudioService.start()           ├── AudioService.stop()
          │                                  │
          ├── Atualiza UI (vermelho)         ├── TfliteService.predict()
          │                                  │
          └── Inicia contador 5s             └── Navega para ResultScreen
```

---

## 7. Fluxo Completo: Do Toque ao Resultado

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  USUÁRIO                                                                     │
│    │                                                                         │
│    ▼                                                                         │
│  [SEGURA BOTÃO]                                                              │
│    │                                                                         │
│    ▼                                                                         │
│  AudioService.startRecording()                                              │
│    │   ▶ Inicia gravação em 16kHz, mono                                     │
│    │   ▶ Salva como /temp/recording.wav                                     │
│    │                                                                         │
│    ▼                                                                         │
│  [SOLTA BOTÃO após ~5 segundos]                                             │
│    │                                                                         │
│    ▼                                                                         │
│  AudioService.stopRecording() → retorna path do WAV                         │
│    │                                                                         │
│    ▼                                                                         │
│  TfliteService.predict(audioPath)                                           │
│    │                                                                         │
│    ├── AudioPreprocessor.processAudio()                                     │
│    │     ├── _readWavFile()           → List<double>                        │
│    │     ├── _normalizeDuration()     → 80000 amostras                      │
│    │     ├── _computeSTFT()           → [157, 1025] magnitudes              │
│    │     ├── _applyMelFilterbank()    → [128, 157] mel energies             │
│    │     └── _powerToDb()             → [128, 157] em dB                    │
│    │                                                                         │
│    ├── _checkMinimumVolume()          → Rejeita silêncio                    │
│    │                                                                         │
│    ├── _prepareInputTensor()          → [1, 128, 157, 3] normalizado        │
│    │                                                                         │
│    └── interpreter.run()              → [1, 3] probabilidades               │
│                                                                              │
│    ▼                                                                         │
│  Navigator.push(ResultScreen)                                               │
│    │                                                                         │
│    ▼                                                                         │
│  USUÁRIO VÊ RESULTADO                                                        │
│    ╔═══════════════════════════╗                                             │
│    ║   Bronchitis: 45%         ║                                             │
│    ║   Normal: 30%             ║                                             │
│    ║   Pneumonia: 25%          ║                                             │
│    ╚═══════════════════════════╝                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Tecnologias Utilizadas no App

| Componente | Tecnologia |
|------------|------------|
| Framework | Flutter 3.x |
| Linguagem | Dart |
| FFT | fftea (pacote Dart) |
| Inferência ML | tflite_flutter |
| Gravação | record (pacote Flutter) |
| Fontes | google_fonts |
| Animações | flutter_animate |

---

## 9. Assets Necessários

```
respiratory_app/assets/
├── model/
│   ├── model.tflite    # Modelo MobileNetV2 (2.7 MB)
│   └── labels.txt      # Classes: Bronchitis, Normal, Pneumonia
```

**pubspec.yaml:**
```yaml
flutter:
  assets:
    - assets/model/model.tflite
    - assets/model/labels.txt
```

---

## 10. Resumo

O aplicativo implementa um pipeline **end-to-end** de Machine Learning em dispositivo móvel:

1. **Gravação**: Captura 5 segundos de áudio em 16kHz
2. **DSP**: Converte para Log-Mel Spectrogram usando FFT em Dart
3. **Validação**: Rejeita silêncio para evitar falsos positivos
4. **Normalização**: Ajusta para range [-1, 1] e formato RGB
5. **Inferência**: Executa MobileNetV2 via TensorFlow Lite
6. **Resultado**: Exibe probabilidades das 3 classes

Tudo funciona **100% offline**, com latência de **<1 segundo** em smartphones modernos.
