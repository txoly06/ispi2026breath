#!/usr/bin/env python3
"""
=============================================================================
FASE 2: TREINAMENTO DO MODELO DE DETECÇÃO DE DOENÇAS RESPIRATÓRIAS
=============================================================================

Script para treinar uma rede neural baseada em MobileNetV2 (Transfer Learning)
para classificar sons respiratórios em: Normal, Pneumonia, Bronchitis.

Autor: Projeto Escolar ISPI 2026
Versão: 1.0.0

INSTALAÇÃO DE DEPENDÊNCIAS:
----------------------------
pip install tensorflow numpy scikit-learn matplotlib seaborn

USO:
----
python train_model.py

SAÍDAS:
--------
- models/best_model.keras       (Modelo treinado)
- models/model.tflite           (Modelo para mobile)
- models/labels.txt             (Nomes das classes)
- training_history.png          (Gráficos de treino)
- confusion_matrix.png          (Matriz de confusão)
"""

import os
import warnings
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Suprimir warnings do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import class_weight

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

class TrainingConfig:
    """Configurações centralizadas para treinamento."""
    
    # Caminhos
    DATA_PATH: str = "./processed_data"
    MODEL_PATH: str = "./models"
    
    # Arquitetura
    INPUT_SHAPE: Tuple[int, int, int] = (128, 157, 3)  # (height, width, channels)
    NUM_CLASSES: int = 3
    
    # Treinamento
    BATCH_SIZE: int = 16
    EPOCHS: int = 50
    LEARNING_RATE: float = 1e-4
    
    # Regularização
    DROPOUT_RATE: float = 0.4
    
    # Early Stopping
    PATIENCE: int = 8
    
    # Random seed
    RANDOM_SEED: int = 42


# Definir seed para reprodutibilidade
np.random.seed(TrainingConfig.RANDOM_SEED)
tf.random.set_seed(TrainingConfig.RANDOM_SEED)


# =============================================================================
# CARREGAMENTO DE DADOS
# =============================================================================

def load_data(data_path: str) -> Dict[str, np.ndarray]:
    """
    Carrega os dados pré-processados salvos em formato NumPy.
    
    Args:
        data_path: Caminho para a pasta com os arquivos .npy
    
    Returns:
        Dicionário com X_train, y_train, X_val, y_val, X_test, y_test, class_names
    """
    data_path = Path(data_path)
    
    print("[INFO] Carregando dados pré-processados...")
    
    data = {
        'X_train': np.load(data_path / "X_train.npy"),
        'y_train': np.load(data_path / "y_train.npy"),
        'X_val': np.load(data_path / "X_validation.npy"),
        'y_val': np.load(data_path / "y_validation.npy"),
        'X_test': np.load(data_path / "X_test.npy"),
        'y_test': np.load(data_path / "y_test.npy"),
        'class_names': np.load(data_path / "class_names.npy", allow_pickle=True).tolist()
    }
    
    print(f"[INFO] Dados carregados:")
    print(f"  - Treino:     {data['X_train'].shape} | Labels: {data['y_train'].shape}")
    print(f"  - Validação:  {data['X_val'].shape} | Labels: {data['y_val'].shape}")
    print(f"  - Teste:      {data['X_test'].shape} | Labels: {data['y_test'].shape}")
    print(f"  - Classes:    {data['class_names']}")
    
    return data


def preprocess_for_mobilenet(X: np.ndarray) -> np.ndarray:
    """
    Prepara os espectrogramas para a MobileNetV2.
    
    Conversões realizadas:
    1. Grayscale (1 canal) → RGB (3 canais) por repetição
    2. Normalização para range [-1, 1] (esperado pela MobileNetV2)
    
    Args:
        X: Array de espectrogramas com shape (N, H, W, 1)
    
    Returns:
        Array preparado com shape (N, H, W, 3)
    """
    print(f"[INFO] Shape original: {X.shape}")
    
    # Verificar se já tem 3 canais
    if X.shape[-1] == 3:
        print("[INFO] Dados já estão em RGB")
        X_rgb = X
    elif X.shape[-1] == 1:
        # Converter Grayscale → RGB (repetir canal 3x)
        X_rgb = np.repeat(X, 3, axis=-1)
        print(f"[INFO] Convertido para RGB: {X_rgb.shape}")
    else:
        raise ValueError(f"Shape inesperado: {X.shape}. Esperado (N, H, W, 1) ou (N, H, W, 3)")
    
    # Normalizar para [-1, 1] (padrão da MobileNetV2)
    # Espectrogramas geralmente estão em dB (valores negativos)
    X_min = X_rgb.min()
    X_max = X_rgb.max()
    X_normalized = 2 * (X_rgb - X_min) / (X_max - X_min) - 1
    
    print(f"[INFO] Normalizado: min={X_normalized.min():.2f}, max={X_normalized.max():.2f}")
    
    return X_normalized.astype(np.float32)


# =============================================================================
# DATA AUGMENTATION
# =============================================================================

def create_data_generators(X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           batch_size: int) -> Tuple:
    """
    Cria geradores de dados com Data Augmentation para treino.
    
    Augmentações aplicadas (conservadoras para espectrogramas):
    - Zoom: ±10%
    - Shift horizontal: ±10% (simula variação temporal)
    - Shift vertical: ±5% (simula variação de frequência)
    - Não usamos flip horizontal (inverteria o eixo temporal)
    
    Args:
        X_train, y_train: Dados de treino
        X_val, y_val: Dados de validação
        batch_size: Tamanho do batch
    
    Returns:
        Tuple (train_generator, val_generator, steps_per_epoch, validation_steps)
    """
    # Gerador de treino COM augmentation
    train_datagen = ImageDataGenerator(
        zoom_range=0.1,           # Zoom ±10%
        width_shift_range=0.1,    # Shift horizontal ±10%
        height_shift_range=0.05,  # Shift vertical ±5%
        fill_mode='constant',     # Preencher com zeros
        cval=0.0
    )
    
    # Gerador de validação SEM augmentation
    val_datagen = ImageDataGenerator()
    
    # Criar generators
    train_generator = train_datagen.flow(
        X_train, y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=TrainingConfig.RANDOM_SEED
    )
    
    val_generator = val_datagen.flow(
        X_val, y_val,
        batch_size=batch_size,
        shuffle=False
    )
    
    steps_per_epoch = len(X_train) // batch_size
    validation_steps = len(X_val) // batch_size
    
    # Garantir pelo menos 1 step
    steps_per_epoch = max(1, steps_per_epoch)
    validation_steps = max(1, validation_steps)
    
    print(f"[INFO] Data Augmentation configurado:")
    print(f"  - Zoom: ±10%, Shift H: ±10%, Shift V: ±5%")
    print(f"  - Steps por época: {steps_per_epoch}")
    print(f"  - Validation steps: {validation_steps}")
    
    return train_generator, val_generator, steps_per_epoch, validation_steps


# =============================================================================
# CONSTRUÇÃO DO MODELO
# =============================================================================

def build_model(input_shape: Tuple[int, int, int], 
                num_classes: int,
                dropout_rate: float = 0.4) -> keras.Model:
    """
    Constrói modelo baseado em MobileNetV2 com Transfer Learning.
    
    Arquitetura:
    1. MobileNetV2 (pré-treinada, sem top layers, congelada inicialmente)
    2. Global Average Pooling
    3. Dense layers com Dropout
    4. Softmax output
    
    Args:
        input_shape: Shape da entrada (H, W, C)
        num_classes: Número de classes de saída
        dropout_rate: Taxa de dropout
    
    Returns:
        Modelo Keras compilado
    """
    print("[INFO] Construindo modelo MobileNetV2...")
    print(f"  - Input shape: {input_shape}")
    print(f"  - Classes: {num_classes}")
    print(f"  - Dropout: {dropout_rate}")
    
    # Carregar MobileNetV2 pré-treinada (sem camadas de classificação)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet',
        pooling=None
    )
    
    # Congelar base model (Transfer Learning)
    base_model.trainable = False
    
    # Construir modelo completo
    inputs = keras.Input(shape=input_shape)
    
    # Passar pela base
    x = base_model(inputs, training=False)
    
    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    # Camadas densas
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Camada de saída
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name="RespiratoryClassifier")
    
    # Compilar
    model.compile(
        optimizer=optimizers.Adam(learning_rate=TrainingConfig.LEARNING_RATE),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"[INFO] Modelo construído:")
    print(f"  - Total params: {model.count_params():,}")
    print(f"  - Trainable params: {sum(tf.keras.backend.count_params(w) for w in model.trainable_weights):,}")
    
    return model


# =============================================================================
# TREINAMENTO
# =============================================================================

def train_model(model: keras.Model,
                train_gen, val_gen,
                steps_per_epoch: int,
                validation_steps: int,
                epochs: int,
                model_path: str,
                class_weights_dict: Dict[int, float] = None) -> keras.callbacks.History:
    """
    Treina o modelo com callbacks de EarlyStopping e ModelCheckpoint.
    
    Args:
        model: Modelo Keras
        train_gen, val_gen: Geradores de dados
        steps_per_epoch, validation_steps: Steps por época
        epochs: Número máximo de épocas
        model_path: Caminho para salvar o modelo
    
    Returns:
        Histórico de treinamento
    """
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    
    best_model_path = model_path / "best_model.keras"
    
    # Callbacks
    callbacks_list = [
        # Salvar melhor modelo
        callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        # Parar cedo se não melhorar
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            mode='max',
            patience=TrainingConfig.PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduzir LR se estagnar
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    print("\n" + "=" * 60)
    print("INICIANDO TREINAMENTO")
    print("=" * 60)
    
    if class_weights_dict:
        print(f"[INFO] Class Weights aplicados: {class_weights_dict}")
    
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks_list,
        class_weight=class_weights_dict,  # Compensar desbalanceamento
        verbose=1
    )
    
    print(f"\n[INFO] Melhor modelo salvo em: {best_model_path}")
    
    return history


# =============================================================================
# AVALIAÇÃO E VISUALIZAÇÃO
# =============================================================================

def plot_training_history(history: keras.callbacks.History, 
                          output_path: str) -> None:
    """
    Plota gráficos de loss e accuracy do treinamento.
    
    Args:
        history: Histórico de treinamento
        output_path: Caminho para salvar a imagem
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Treino', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Validação', linewidth=2)
    axes[0].set_title('Accuracy por Época', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Treino', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Validação', linewidth=2)
    axes[1].set_title('Loss por Época', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[SALVO] Gráficos de treinamento: {output_path}")


def evaluate_model(model: keras.Model,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   class_names: list,
                   output_path: str) -> Dict:
    """
    Avalia o modelo no conjunto de teste e gera relatórios.
    
    Args:
        model: Modelo treinado
        X_test, y_test: Dados de teste
        class_names: Nomes das classes
        output_path: Caminho para salvar a matriz de confusão
    
    Returns:
        Dicionário com métricas
    """
    print("\n" + "=" * 60)
    print("AVALIAÇÃO NO CONJUNTO DE TESTE")
    print("=" * 60)
    
    # Predições
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Loss e Accuracy
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULTADOS]")
    print(f"  - Test Loss:     {test_loss:.4f}")
    print(f"  - Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Relatório de classificação
    print(f"\n[RELATÓRIO DE CLASSIFICAÇÃO]")
    print("-" * 60)
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 14}
    )
    plt.title('Matriz de Confusão', fontsize=16, fontweight='bold')
    plt.xlabel('Predito', fontsize=12)
    plt.ylabel('Real', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n[SALVO] Matriz de confusão: {output_path}")
    
    return {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'confusion_matrix': cm,
        'classification_report': report
    }


# =============================================================================
# EXPORTAÇÃO PARA TFLITE
# =============================================================================

def export_to_tflite(model_path: str, 
                     class_names: list,
                     optimize: bool = True) -> str:
    """
    Converte o modelo Keras para TensorFlow Lite para uso em mobile.
    
    Usa SavedModel como intermediário para evitar bugs TF 2.16 + Keras 3.
    
    Args:
        model_path: Caminho para o modelo .keras
        class_names: Lista com nomes das classes
        optimize: Se True, aplica otimizações padrão
    
    Returns:
        Caminho para o arquivo .tflite gerado
    """
    print("\n" + "=" * 60)
    print("EXPORTAÇÃO PARA TENSORFLOW LITE")
    print("=" * 60)
    
    model_path = Path(model_path)
    output_dir = model_path.parent
    
    # Carregar modelo
    model = keras.models.load_model(model_path)
    print(f"[INFO] Modelo carregado: {model_path}")
    
    # Salvar como SavedModel (intermediário para evitar bugs)
    saved_model_path = output_dir / "saved_model_temp"
    model.export(str(saved_model_path))
    print(f"[INFO] SavedModel temporário criado: {saved_model_path}")
    
    # Converter para TFLite a partir do SavedModel
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_path))
        
        if optimize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            print("[INFO] Otimização padrão aplicada")
        
        tflite_model = converter.convert()
        
        # Salvar modelo TFLite
        tflite_path = output_dir / "model.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"[SALVO] Modelo TFLite: {tflite_path}")
        print(f"  - Tamanho: {os.path.getsize(tflite_path) / 1024 / 1024:.2f} MB")
        
    except Exception as e:
        print(f"[AVISO] Conversão TFLite falhou: {e}")
        print("[INFO] O modelo .keras ainda pode ser usado diretamente.")
        tflite_path = None
    
    # Limpar SavedModel temporário
    import shutil
    if saved_model_path.exists():
        shutil.rmtree(saved_model_path)
    
    # Salvar labels.txt (sempre)
    labels_path = output_dir / "labels.txt"
    with open(labels_path, 'w') as f:
        for i, name in enumerate(class_names):
            f.write(f"{name}\n")
    
    print(f"[SALVO] Labels: {labels_path}")
    print(f"  - Classes: {class_names}")
    
    return str(tflite_path) if tflite_path else None


# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================

def main():
    """Função principal que executa todo o pipeline de treinamento."""
    
    print("=" * 60)
    print("FASE 2: TREINAMENTO DO MODELO DE IA")
    print("=" * 60)
    print(f"\n[CONFIG] Batch Size: {TrainingConfig.BATCH_SIZE}")
    print(f"[CONFIG] Epochs: {TrainingConfig.EPOCHS}")
    print(f"[CONFIG] Learning Rate: {TrainingConfig.LEARNING_RATE}")
    print(f"[CONFIG] Dropout: {TrainingConfig.DROPOUT_RATE}")
    print(f"[CONFIG] Early Stopping Patience: {TrainingConfig.PATIENCE}")
    
    # 1. Carregar dados
    print("\n" + "-" * 60)
    print("[ETAPA 1/6] Carregando dados...")
    print("-" * 60)
    data = load_data(TrainingConfig.DATA_PATH)
    
    # 2. Preparar dados para MobileNetV2
    print("\n" + "-" * 60)
    print("[ETAPA 2/6] Preparando dados para MobileNetV2...")
    print("-" * 60)
    X_train = preprocess_for_mobilenet(data['X_train'])
    X_val = preprocess_for_mobilenet(data['X_val'])
    X_test = preprocess_for_mobilenet(data['X_test'])
    
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    class_names = data['class_names']
    
    # 3. Criar data generators
    print("\n" + "-" * 60)
    print("[ETAPA 3/6] Configurando Data Augmentation...")
    print("-" * 60)
    train_gen, val_gen, steps, val_steps = create_data_generators(
        X_train, y_train, X_val, y_val, TrainingConfig.BATCH_SIZE
    )
    
    # 4. Construir modelo
    print("\n" + "-" * 60)
    print("[ETAPA 4/6] Construindo modelo...")
    print("-" * 60)
    input_shape = X_train.shape[1:]  # (H, W, C)
    model = build_model(
        input_shape=input_shape,
        num_classes=len(class_names),
        dropout_rate=TrainingConfig.DROPOUT_RATE
    )
    
    # Mostrar resumo
    model.summary()
    
    # 5. Calcular Class Weights para compensar desbalanceamento
    print("\n" + "-" * 60)
    print("[ETAPA 5/7] Calculando Class Weights...")
    print("-" * 60)
    
    # Converter one-hot para labels se necessário
    if len(y_train.shape) > 1:
        y_train_labels = np.argmax(y_train, axis=1)
    else:
        y_train_labels = y_train
    
    class_weights_values = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_labels),
        y=y_train_labels
    )
    class_weights_dict = dict(enumerate(class_weights_values))
    
    print(f"[INFO] Distribuição de classes no treino:")
    for idx, name in enumerate(class_names):
        count = np.sum(y_train_labels == idx)
        weight = class_weights_dict.get(idx, 1.0)
        print(f"  - {name}: {count} amostras (peso: {weight:.4f})")
    
    # 6. Treinar
    print("\n" + "-" * 60)
    print("[ETAPA 6/7] Treinando modelo...")
    print("-" * 60)
    history = train_model(
        model=model,
        train_gen=train_gen,
        val_gen=val_gen,
        steps_per_epoch=steps,
        validation_steps=val_steps,
        epochs=TrainingConfig.EPOCHS,
        model_path=TrainingConfig.MODEL_PATH,
        class_weights_dict=class_weights_dict
    )
    
    # Plotar histórico
    plot_training_history(history, "training_history.png")
    
    # 7. Avaliar
    print("\n" + "-" * 60)
    print("[ETAPA 7/7] Avaliando modelo...")
    print("-" * 60)
    metrics = evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        output_path="confusion_matrix.png"
    )
    
    # 7. Exportar para TFLite
    export_to_tflite(
        model_path=f"{TrainingConfig.MODEL_PATH}/best_model.keras",
        class_names=class_names,
        optimize=True
    )
    
    # Resumo final
    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"""
ARQUIVOS GERADOS:
  - Modelo Keras:    {TrainingConfig.MODEL_PATH}/best_model.keras
  - Modelo TFLite:   {TrainingConfig.MODEL_PATH}/model.tflite
  - Labels:          {TrainingConfig.MODEL_PATH}/labels.txt
  - Histórico:       training_history.png
  - Confusão:        confusion_matrix.png

MÉTRICAS FINAIS:
  - Test Accuracy: {metrics['test_accuracy']*100:.2f}%
  - Test Loss:     {metrics['test_loss']:.4f}

PRÓXIMOS PASSOS:
  1. Copie 'model.tflite' e 'labels.txt' para o app mobile
  2. Use o TensorFlow Lite Interpreter para inferência
  3. Input esperado: Espectrograma Log-Mel (128x157x3), normalizado [-1, 1]
""")
    
    return metrics


if __name__ == "__main__":
    main()
