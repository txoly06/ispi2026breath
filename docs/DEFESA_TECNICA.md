# Defesa Técnica Completa: Sistema de Detecção de Doenças Respiratórias
**Projeto: ISPI 2026 - Engenharia do Conhecimento**

---

## Índice
1. [Pipeline de Pré-processamento de Áudio](#1-pipeline-de-pré-processamento-de-áudio)
2. [Técnicas Avançadas de Treinamento](#2-técnicas-avançadas-de-treinamento)
3. [Interpretação dos Resultados](#3-interpretação-dos-resultados)
4. [Geração da Curva ROC](#4-geração-da-curva-roc)

---

## 1. Pipeline de Pré-processamento de Áudio

### 1.1. Visão Geral (`audio_preprocessing.py`)

O pré-processamento converte áudios brutos em dados estruturados para a rede neural. É a etapa mais crítica, pois a qualidade dos dados determina o limite superior do modelo.

### 1.2. Etapas do Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. CARREGAMENTO                                                  │
│    Áudio → Mono, 16kHz (librosa.load)                           │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 2. NORMALIZAÇÃO DE DURAÇÃO                                       │
│    Cortar ou Padding → 5 segundos fixos                         │
│    (Captura ciclo respiratório completo)                        │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 3. FILTRO BUTTERWORTH BANDPASS                                   │
│    Mantém: 100Hz - 4000Hz                                       │
│    Remove: ruído cardíaco (<100Hz), ruído ambiente (>4kHz)      │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 4. NORMALIZAÇÃO DE AMPLITUDE                                     │
│    Escala para [-1, 1]                                          │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 5. EXTRAÇÃO DE LOG-MEL SPECTROGRAM                              │
│    - 128 bandas Mel                                             │
│    - FFT de 2048 pontos                                         │
│    - Hop Length de 512                                          │
│    - Conversão para dB (escala logarítmica)                     │
└─────────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│ 6. DIVISÃO ESTRATIFICADA                                        │
│    70% Treino | 15% Validação | 15% Teste                       │
│    (Mantém proporção das classes em cada split)                 │
└─────────────────────────────────────────────────────────────────┘
```

### 1.3. Parâmetros Técnicos Justificados

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| **Sample Rate** | 16.000 Hz | Padrão para voz e sons médicos; captura frequências até 8kHz (Nyquist) |
| **Duração** | 5 segundos | Tempo mínimo para um ciclo respiratório completo (inspiração + expiração) |
| **Filtro Bandpass** | 100-4000 Hz | Remove batimentos cardíacos (<100Hz) e ruído eletrônico (>4kHz) |
| **N° Bandas Mel** | 128 | Alta resolução espectral para distinguir padrões sutis |
| **Tamanho FFT** | 2048 | Boa resolução de frequência (~7.8Hz por bin) |
| **Hop Length** | 512 | Sobreposição de 75% para suavidade temporal |

### 1.4. Mapeamento de Classes

O dataset ICBHI original possui várias categorias. Simplificamos para 3 classes clinicamente relevantes:

| Classe Original | Classe Final | Justificativa |
|-----------------|--------------|---------------|
| COPD | **Bronchitis** | DPOC é essencialmente bronquite crônica |
| Healthy | **Normal** | Pacientes sem patologia detectada |
| Pneumonia | **Pneumonia** | Mantida |

---

## 2. Técnicas Avançadas de Treinamento

### 2.1. O Problema do Desbalanceamento

O dataset ICBHI é extremamente desbalanceado:

| Classe | Amostras | Proporção |
|--------|----------|-----------|
| Bronchitis | ~840 | 85% |
| Normal | ~70 | 7% |
| Pneumonia | ~74 | 8% |

**Consequência**: Um modelo ingênuo classificaria tudo como "Bronchitis" e teria 85% de acurácia, mas seria clinicamente inútil.

### 2.2. Focal Loss

A **Focal Loss** é uma função de perda desenvolvida pelo Facebook AI Research para lidar com desbalanceamento extremo.

**Fórmula:**
```
FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)
```

**Parâmetros utilizados:**
- `γ (gamma) = 2.0`: Controla o "foco" em exemplos difíceis
- `α (alpha)`: Pesos por classe
  - Bronchitis: 0.10 (muitas amostras → peso baixo)
  - Normal: 0.35 (poucas amostras → peso médio)
  - Pneumonia: 0.55 (crítica + poucos dados → peso alto)

**Efeito prático:**
- Exemplo fácil (p=0.95): perda quase zero
- Exemplo difícil (p=0.30): perda amplificada

### 2.3. Class Weights Agressivos

Além da Focal Loss, aplicamos pesos adicionais durante o treinamento:

| Classe | Peso Calculado | Interpretação |
|--------|----------------|---------------|
| Bronchitis | 1.0x | Referência |
| Normal | 5.7x | Erro custa 5.7x mais |
| Pneumonia | 15.4x | Erro custa 15.4x mais |

### 2.4. Treinamento em Duas Fases (Transfer Learning)

**Fase 1: Base Congelada (30 épocas)**
- MobileNetV2 pré-treinada no ImageNet: **congelada**
- Apenas camadas de classificação são treinadas
- Learning Rate: 1e-3 (alto)
- Objetivo: Ajustar rapidamente o classificador

**Fase 2: Fine-Tuning Profundo (20 épocas)**
- Últimas 50 camadas da MobileNetV2: **descongeladas**
- Learning Rate: 1e-5 (muito baixo)
- Objetivo: Adaptar features visuais para espectrogramas

### 2.5. Arquitetura Final do Modelo

```
┌────────────────────────────────────────────┐
│ INPUT: Espectrograma (128 × 157 × 3)       │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ MobileNetV2 (ImageNet)                     │
│ - Inverted Residuals                       │
│ - Depthwise Separable Convolutions         │
│ - 3.4M parâmetros                          │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ Global Average Pooling 2D                  │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ Dense(512) + BatchNorm + Dropout(0.5)      │
│ Regularização L2 = 0.01                    │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ Dense(256) + BatchNorm + Dropout(0.5)      │
│ Regularização L2 = 0.01                    │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ Dense(128) + Dropout(0.25)                 │
└────────────────────┬───────────────────────┘
                     ▼
┌────────────────────────────────────────────┐
│ Dense(3) + Softmax                         │
│ Output: [Bronchitis, Normal, Pneumonia]    │
└────────────────────────────────────────────┘
```

### 2.6. Data Augmentation

Para aumentar artificialmente o dataset e evitar overfitting:

| Transformação | Intervalo | Objetivo |
|---------------|-----------|----------|
| Rotação | ±10° | Variações na posição do estetoscópio |
| Deslocamento Horizontal | ±15% | Variação temporal |
| Deslocamento Vertical | ±10% | Variação de intensidade |
| Zoom | ±15% | Variação de escala |

---

## 3. Interpretação dos Resultados

### 3.1. Matriz de Confusão

![Matriz de Confusão](../outputs/graphs/confusion_matrix_v2.png)

**Como interpretar:**
- **Diagonal principal** (azul escuro): Predições corretas
- **Fora da diagonal** (azul claro): Erros

**Análise por classe:**
| Classe | Acertos | Erros | Observação |
|--------|---------|-------|------------|
| Bronchitis | 87 | 32 | Confunde com Pneumonia (27 casos) |
| Normal | 15 | 6 | Boa precisão considerando poucos dados |
| Pneumonia | 5 | 3 | Recall baixo, mas esperado com 8 amostras |

### 3.2. Curva ROC (Receiver Operating Characteristic)

![Curva ROC](../outputs/graphs/roc_curve.png)

**O que é a Curva ROC?**
Mostra a relação entre Taxa de Verdadeiros Positivos (TPR) e Taxa de Falsos Positivos (FPR) para diferentes limiares de classificação.

**Como interpretar:**
- **Linha diagonal tracejada**: Classificador aleatório (ruim)
- **Curvas acima da diagonal**: Melhor que aleatório
- **AUC (Área Sob a Curva)**: Quanto mais próximo de 1.0, melhor

**Resultados por classe:**
| Classe | AUC | Interpretação |
|--------|-----|---------------|
| Bronchitis | 0.90 | Excelente discriminação |
| Normal | 0.87 | Muito boa discriminação |
| Pneumonia | 0.62 | Moderada (poucos dados de treino) |

### 3.3. Histórico de Treinamento

![Histórico de Treinamento](../outputs/graphs/training_history_v2.png)

**Gráfico da Esquerda (Accuracy):**
- **Linha azul**: Acurácia no conjunto de treino
- **Linha laranja**: Acurácia no conjunto de validação
- **Linha vermelha tracejada**: Início do Fine-tuning (época 30)

**Gráfico da Direita (Loss):**
- Mostra a redução da função de perda ao longo das épocas
- Convergência indica que o modelo aprendeu

**Observações:**
1. Há oscilação nas curvas devido ao tamanho pequeno do dataset
2. A linha vermelha marca a transição para Fine-tuning
3. Após o Fine-tuning, a validação estabiliza (~72-85%)

---

## 4. Geração da Curva ROC

### 4.1. Script `generate_roc.py`

O script calcula a curva ROC para classificação multi-classe usando a estratégia **One-vs-Rest (OvR)**.

**Processo:**
1. Carrega o modelo treinado (`best_model_v2.keras`)
2. Carrega os dados de teste (`X_test.npy`, `y_test.npy`)
3. Gera predições probabilísticas para cada classe
4. Calcula TPR e FPR para cada classe separadamente
5. Plota as 3 curvas no mesmo gráfico

### 4.2. Binarização One-vs-Rest

Para calcular ROC em problemas multi-classe, cada classe é tratada como um problema binário:

| Classe Alvo | Positivo | Negativo |
|-------------|----------|----------|
| Bronchitis | Bronchitis | Normal + Pneumonia |
| Normal | Normal | Bronchitis + Pneumonia |
| Pneumonia | Pneumonia | Bronchitis + Normal |

### 4.3. Fórmulas

**Taxa de Verdadeiros Positivos (TPR / Recall):**
```
TPR = VP / (VP + FN)
```

**Taxa de Falsos Positivos (FPR):**
```
FPR = FP / (FP + VN)
```

**Área Sob a Curva (AUC):**
```
AUC = ∫ TPR d(FPR)
```

---

## 5. Resumo dos Resultados Finais

| Métrica | Valor |
|---------|-------|
| **Acurácia Global** | 72.3% - 85.1% |
| **AUC Média** | 0.80 |
| **Tamanho do Modelo** | 2.7 MB (TFLite) |
| **Tempo de Inferência** | <1 segundo (mobile) |

---

## 6. Tecnologias Utilizadas

| Componente | Tecnologia |
|------------|------------|
| Processamento de Áudio | Librosa, SciPy |
| Deep Learning | TensorFlow 2.x, Keras |
| Modelo Base | MobileNetV2 (ImageNet) |
| Deploy Mobile | TensorFlow Lite |
| Aplicativo | Flutter (Dart) |
| Visualizações | Matplotlib, Seaborn |

---

## 7. Link do Repositório

🔗 **GitHub:** https://github.com/txoly06/ispi2026breath

---

**Conclusão:** O sistema implementa um pipeline completo de Machine Learning para classificação de sons respiratórios, utilizando técnicas avançadas (Focal Loss, Fine-tuning, Class Weights) para lidar com o desafio do desbalanceamento de classes, atingindo resultados satisfatórios para uma ferramenta de triagem preliminar.
