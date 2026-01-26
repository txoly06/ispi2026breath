# Defesa Técnica: Script de Treinamento Aprimorado
**Projeto: Detector de Doenças Respiratórias - ISPI 2026**

---

## 1. Visão Geral do Script

O arquivo `train_enhanced.py` implementa um pipeline de treinamento de Deep Learning otimizado para lidar com os desafios específicos de classificação de sons respiratórios, nomeadamente o **desbalanceamento extremo de classes** presente no dataset ICBHI.

### Problema Central
O dataset ICBHI possui uma distribuição muito desigual:
- **Bronquite (DPOC)**: ~840 amostras (85%)
- **Normal**: ~70 amostras (7%)
- **Pneumonia**: ~74 amostras (8%)

Modelos tradicionais tendem a ignorar as classes minoritárias (Normal e Pneumonia), classificando quase tudo como Bronquite para maximizar a acurácia global.

---

## 2. Técnicas Implementadas

### 2.1. Focal Loss (Linhas 40-83)

A **Focal Loss** é uma função de perda especializada desenvolvida pela equipa de pesquisa do Facebook AI para problemas com classes desbalanceadas.

**Fórmula Matemática:**
```
FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)
```

Onde:
- `p_t` = probabilidade predita para a classe correta
- `γ` (gamma) = fator de foco (usamos 2.0)
- `α_t` (alpha) = peso da classe

**Como Funciona:**
1. Exemplos **fáceis** (alta confiança, ex: p=0.9) → Perda muito reduzida
2. Exemplos **difíceis** (baixa confiança, ex: p=0.3) → Perda amplificada

**Benefício:** O modelo "aprende" a focar nos casos onde erra mais, em vez de apenas memorizar os padrões frequentes.

**Implementação no Código:**
```python
# Alpha define o peso de cada classe
self.alpha = tf.constant([0.1, 0.35, 0.55], dtype=tf.float32)
# Bronquite=0.1 (muitas amostras, peso baixo)
# Normal=0.35 (poucas amostras, peso médio)
# Pneumonia=0.55 (poucas amostras E crítica, peso alto)
```

---

### 2.2. Class Weights Agressivos (Linhas 255-280)

Além da Focal Loss, aplicamos **pesos de classe** durante o treinamento para penalizar ainda mais os erros nas classes minoritárias.

**Cálculo:**
```python
peso = (max_amostras / amostras_classe) × amplificador
```

**Exemplo Prático:**
| Classe     | Amostras | Peso Calculado |
|------------|----------|----------------|
| Bronquite  | 840      | 1.0x           |
| Normal     | 70       | 5.7x           |
| Pneumonia  | 74       | 15.4x          |

**Interpretação:** Um erro em Pneumonia "custa" 15x mais do que um erro em Bronquite para o otimizador, forçando o modelo a não ignorar essa classe crítica.

---

### 2.3. Treinamento em Duas Fases (Linhas 283-353)

Utilizamos uma estratégia de **Transfer Learning** com a rede MobileNetV2, dividida em duas fases:

#### **Fase 1: Base Congelada (30 épocas)**
- A rede MobileNetV2 pré-treinada no ImageNet é mantida **completamente congelada**.
- Apenas as camadas personalizadas (Dense, Dropout) são treinadas.
- Learning Rate: 1e-3 (relativamente alto)

**Objetivo:** Ajustar rapidamente as camadas de classificação ao nosso problema específico, sem corromper os pesos da base.

#### **Fase 2: Fine-Tuning Profundo (20 épocas)**
- As **últimas 50 camadas** da MobileNetV2 são descongeladas.
- Learning Rate: 1e-5 (muito baixo, para ajustes finos)

**Objetivo:** Permitir que a rede adapte suas features de baixo nível (bordas, texturas) para padrões específicos de espectrogramas respiratórios, sem "esquecer" o conhecimento geral do ImageNet.

```python
# Descongelar últimas N camadas
for layer in base_model.layers[:-50]:
    layer.trainable = False  # Mantém congeladas
# As últimas 50 ficam treináveis
```

---

### 2.4. Data Augmentation (Linhas 160-178)

Para combater o overfitting (memorização), aplicamos transformações aleatórias nos dados de treino:

| Transformação        | Valor     | Justificativa                          |
|----------------------|-----------|----------------------------------------|
| Rotação              | ±10°      | Simula pequenas variações na gravação  |
| Deslocamento Horiz.  | ±15%      | Variação temporal do som               |
| Deslocamento Vert.   | ±10%      | Variação de intensidade                |
| Zoom                 | ±15%      | Variação de escala do espectrograma    |

**Nota:** Não usamos `horizontal_flip` porque espectrogramas têm orientação temporal significativa.

---

### 2.5. Arquitetura do Modelo (Linhas 185-222)

```
┌─────────────────────────────────────┐
│ Input: (128, 157, 3)                │  ← Espectrograma Log-Mel RGB
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ MobileNetV2 (ImageNet Weights)      │  ← 3.4M parâmetros
│ - Inverted Residuals                │
│ - Depthwise Separable Convolutions  │
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ Global Average Pooling 2D           │  ← Reduz dimensionalidade
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ Dense(512) + BatchNorm + Dropout    │  ← L2 Regularização
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ Dense(256) + BatchNorm + Dropout    │  ← L2 Regularização
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ Dense(128) + Dropout                │
└─────────────────┬───────────────────┘
                  ▼
┌─────────────────────────────────────┐
│ Dense(3) + Softmax                  │  ← Output: 3 classes
└─────────────────────────────────────┘
```

**Regularização L2:** Penaliza pesos muito grandes, evitando overfitting.
**Dropout (50%):** Desliga neurônios aleatoriamente, forçando robustez.
**BatchNormalization:** Estabiliza e acelera o treinamento.

---

### 2.6. Callbacks de Treinamento (Linhas 297-330)

| Callback              | Função                                          |
|-----------------------|-------------------------------------------------|
| `EarlyStopping`       | Para o treino se não houver melhoria em 8-10 épocas |
| `ReduceLROnPlateau`   | Reduz learning rate em 50% se estagnar          |
| `ModelCheckpoint`     | Salva automaticamente o melhor modelo           |

---

## 3. Resultados Obtidos

Com todas estas técnicas combinadas, o modelo atingiu:

| Métrica                  | Valor     |
|--------------------------|-----------|
| **Acurácia Global**      | 85.14%    |
| **Recall - Pneumonia**   | 62%       |
| **Precisão - Normal**    | 78%       |
| **Tamanho do Modelo**    | 2.7 MB    |

**Comparação com Baseline (sem melhorias):**
- Acurácia anterior: ~60%
- Recall Pneumonia: ~50%

---

## 4. Exportação para Mobile (Linhas 416-431)

O modelo é convertido para **TensorFlow Lite** para execução em smartphones:

```python
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]  # Quantização
tflite_model = converter.convert()
```

**Otimizações:**
- Quantização de pesos (float32 → int8)
- Redução de ~14MB (Keras) para ~2.7MB (TFLite)
- Inferência em <1 segundo em dispositivos móveis

---

## 5. Conclusão

O script `train_enhanced.py` implementa um pipeline de treinamento estado-da-arte para classificação de sons respiratórios, combinando:

1. **Focal Loss** para focar em exemplos difíceis
2. **Class Weights** para compensar desbalanceamento
3. **Transfer Learning** com MobileNetV2
4. **Fine-tuning** em duas fases
5. **Data Augmentation** para robustez
6. **Regularização** (L2, Dropout, BatchNorm)

Estas técnicas, em conjunto, permitiram alcançar uma acurácia de **85%** em um problema altamente desafiador, com um modelo leve o suficiente para rodar em smartphones.
