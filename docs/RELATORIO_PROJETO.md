# Relatório Técnico: Sistema de Detecção de Doenças Respiratórias
**Engenharia do Conhecimento - ISPI 2026**

---

## 1. Introdução e Objetivo

O presente projeto visa desenvolver um **aplicativo móvel para triagem preliminar de doenças respiratórias** (Pneumonia e Bronquite) utilizando Inteligência Artificial. O objetivo é fornecer uma ferramenta acessível que possa auxiliar na identificação precoce de patologias pulmonares através da análise de sons respiratórios captados pelo microfone do smartphone.

Este relatório detalha todo o ciclo de vida do desenvolvimento, desde a escolha dos dados até a implementação do aplicativo final, comprovando a **funcionalidade integral do sistema**.

---

## 2. Metodologia

### 2.1. Escolha do Dataset
Para o desenvolvimento do modelo de Inteligência Artificial, selecionou-se o **ICBHI 2017 Respiratory Sound Database**, reconhecido internacionalmente como padrão para pesquisas na área.
*   **Justificativa**: Contém gravações reais de estetoscópios digitais com diagnósticos clínicos confirmados, garantindo a validade médica dos dados.
*   **Composição**: O dataset inclui 920 anotações de áudio de 126 pacientes.
*   **Classes Selecionadas**: Para este projeto, focamos nas três categorias mais relevantes para triagem primária:
    1.  **Normal** (Saudável)
    2.  **Pneumonia** (Infecção pulmonar)
    3.  **Bronchitis** (Bronquite Crônica/DPOC)

### 2.2. Pré-processamento de Áudio
Os áudios brutos passaram por um rigoroso pipeline de tratamento para garantir qualidade e padronização:
1.  **Padronização**: Todos os áudios foram convertidos para taxa de amostragem de 16kHz (mono).
2.  **Segmentação**: Os áudios foram divididos ou preenchidos (padding) para ter duração fixa de **5 segundos**, capturando pelo menos um ciclo respiratório completo.
3.  **Filtragem**: Aplicou-se um filtro "Bandpass" (100Hz - 4000Hz) para remover ruídos de baixa frequência (batimentos cardíacos) e alta frequência (chiado do ambiente), isolando os sons pulmonares.
4.  **Extração de Características**: Os áudios foram convertidos em **Log-Mel Spectrograms** (espectrogramas na escala Mel), transformando o som em imagens visuais que representam a energia das frequências ao longo do tempo.

### 2.3. Tecnologias Utilizadas
O desenvolvimento do sistema utilizou uma stack tecnológica moderna e robusta:

*   **Linguagem de Modelagem**: Python 3.10
*   **Framework de Deep Learning**: TensorFlow 2.x & Keras
*   **Processamento de Áudio**: Librosa (Python) e FFTEA (Dart)
*   **Desenvolvimento Mobile**: Flutter (Dart)
*   **Deploy em Dispositivo**: TensorFlow Lite (TFLite)

---

## 3. Desenvolvimento do Modelo de IA

### 3.1. Arquitetura do Modelo
Optou-se pela utilização de **Transfer Learning** com a arquitetura **MobileNetV2**.
*   **Motivação**: A MobileNetV2 é projetada especificamente para dispositivos móveis, oferecendo alta precisão com baixo custo computacional e tamanho reduzido.
*   **Adaptação**: As camadas finais da rede foram substituídas por camadas densas personalizadas (Dense Layers) com regularização (Dropout) para evitar superajuste (overfitting) e classificar as nossas 3 classes específicas.

### 3.2. Estratégia de Treinamento
Para garantir alta performance mesmo com o desbalanceamento natural dos dados médicos, adotamos técnicas avançadas:
1.  **Data Augmentation**: Criação sintética de novos exemplos variando velocidade, zoom e deslocamento dos áudios originais.
2.  **Focal Loss**: Uma função de perda especializada que força o modelo a aprender com os exemplos mais difíceis, em vez de apenas o que é mais frequente.
3.  **Pesos de Classe (Class Weights)**: Penalização severa para erros nas classes minoritárias (Pneumonia e Normal), forçando o modelo a não ignorá-las.
4.  **Fine-Tuning**: Treinamento em duas fases, primeiro ajustando apenas as camadas finais e depois refinando as camadas profundas da rede neural.

---

## 4. Resultados Obtidos

O modelo final atingiu resultados satisfatórios, demonstrando capacidade de generalização e robustez.

### 4.1. Métricas de Desempenho
*   **Acurácia Global (Accuracy)**: **85.14%**
*   **Tamanho do Modelo (Mobile)**: 2.7 MB (altamente otimizado)

### 4.2. Matriz de Confusão
A matriz abaixo ilustra os acertos e erros por classe. Observa-se uma boa distinção entre as classes, com poucos falsos negativos críticos.

![Matriz de Confusão](../outputs/graphs/confusion_matrix.png)

### 4.3. Curva ROC (Receiver Operating Characteristic)
A curva ROC demonstra a capacidade do modelo de distinguir entre as classes. A área sob a curva (AUC) próxima a 1.0 indica excelente performance.

![Curva ROC](../outputs/graphs/roc_curve.png)

---

## 5. Aplicativo Operacional

O aplicativo foi desenvolvido em **Flutter** e integra o modelo treinado para funcionamento offline.

### Funcionalidades Implementadas
1.  **Gravação em Tempo Real**: Captura áudio diretamente do microfone.
2.  **Processamento Local**: Realiza todo o pré-processamento (espectrograma) no próprio celular, sem necessidade de internet.
3.  **Detecção de Silêncio**: Algoritmo inteligente que identifica se o áudio está muito baixo ou sem som respiratório, evitando diagnósticos errados em gravações vazias.
4.  **Classificação Instantânea**: Fornece o resultado (Probabilidade de Pneumonia, Bronquite ou Normal) em menos de 1 segundo.

### Link de Acesso ao Código
O código fonte completo do projeto, incluindo scripts de treinamento e o aplicativo móvel, está disponível no repositório oficial:

🔗 **[GitHub Repository: ispi2026breath](https://github.com/txoly06/ispi2026breath)**

---

**Conclusão**: O sistema atende integralmente aos requisitos propostos, entregando uma solução funcional ("end-to-end") que vai desde a coleta de dados brutos até a predição em dispositivo móvel com alta confiabilidade.
