#!/usr/bin/env python3
"""
=============================================================================
TREINAMENTO APRIMORADO - VERSÃO 2.0
=============================================================================

Melhorias implementadas:
1. Focal Loss - Foca em exemplos difíceis e classes minoritárias
2. Class Weights Agressivos - Penaliza fortemente erros em Pneumonia/Normal
3. Fine-tuning Profundo - Descongelamento gradual das camadas
4. Data Augmentation Intensivo

Autor: Projeto ISPI 2026
"""

import os
import warnings
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import classification_report, confusion_matrix

# =============================================================================
# FOCAL LOSS - PARA CLASSES DESBALANCEADAS
# =============================================================================

class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss para lidar com desbalanceamento de classes.
    
    Focal Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    
    onde p_t é a probabilidade da classe correta.
    gamma > 0 reduz a perda para exemplos bem classificados, focando nos difíceis.
    alpha é o peso da classe.
    """
    
    def __init__(self, gamma=2.0, alpha=None, num_classes=3, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.num_classes = num_classes
        # Alpha: peso por classe (índice 0=Bronchitis, 1=Normal, 2=Pneumonia)
        if alpha is None:
            # Pesos inversamente proporcionais à frequência
            self.alpha = tf.constant([0.1, 0.35, 0.55], dtype=tf.float32)
        else:
            self.alpha = tf.constant(alpha, dtype=tf.float32)
    
    def call(self, y_true, y_pred):
        # Converter y_true para one-hot se necessário
        if len(y_true.shape) == 1 or y_true.shape[-1] != self.num_classes:
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), self.num_classes)
        
        # Clipar para estabilidade numérica
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        
        # Cross entropy
        cross_entropy = -y_true * tf.math.log(y_pred)
        
        # Focal weight
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1 - p_t, self.gamma)
        
        # Alpha weight por classe
        alpha_weight = tf.reduce_sum(y_true * self.alpha, axis=-1, keepdims=True)
        
        # Focal loss
        focal_loss = alpha_weight * focal_weight * cross_entropy
        
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))


# =============================================================================
# CONFIGURAÇÕES APRIMORADAS
# =============================================================================

class EnhancedConfig:
    DATA_PATH = "./processed_data"
    MODEL_PATH = "./models"
    
    INPUT_SHAPE = (128, 157, 3)
    NUM_CLASSES = 3
    
    # Treinamento em 2 fases
    BATCH_SIZE = 16
    EPOCHS_PHASE1 = 30  # Base congelada
    EPOCHS_PHASE2 = 20  # Fine-tuning
    
    LEARNING_RATE_PHASE1 = 1e-3
    LEARNING_RATE_PHASE2 = 1e-5  # Muito baixo para fine-tuning
    
    DROPOUT_RATE = 0.5  # Aumentado
    
    # Fine-tuning: quantas camadas descongelar
    UNFREEZE_LAYERS = 50
    
    PATIENCE = 10
    RANDOM_SEED = 42

np.random.seed(EnhancedConfig.RANDOM_SEED)
tf.random.set_seed(EnhancedConfig.RANDOM_SEED)


# =============================================================================
# CARREGAMENTO DE DADOS
# =============================================================================

def load_data(data_path: str) -> Dict[str, np.ndarray]:
    data_path = Path(data_path)
    
    data = {
        'X_train': np.load(data_path / "X_train.npy"),
        'y_train': np.load(data_path / "y_train.npy"),
        'X_val': np.load(data_path / "X_validation.npy"),
        'y_val': np.load(data_path / "y_validation.npy"),
        'X_test': np.load(data_path / "X_test.npy"),
        'y_test': np.load(data_path / "y_test.npy"),
    }
    
    # Carregar nomes das classes
    labels_path = Path("./models/labels.txt")
    if labels_path.exists():
        with open(labels_path) as f:
            data['class_names'] = [line.strip() for line in f if line.strip()]
    else:
        data['class_names'] = ['Bronchitis', 'Normal', 'Pneumonia']
    
    print(f"[DADOS] X_train: {data['X_train'].shape}, y_train: {data['y_train'].shape}")
    print(f"[DADOS] X_val: {data['X_val'].shape}, X_test: {data['X_test'].shape}")
    
    return data


def prepare_data(X: np.ndarray) -> np.ndarray:
    """Prepara dados para MobileNetV2 (3 canais, normalizado [-1, 1])."""
    if X.shape[-1] == 1:
        X = np.repeat(X, 3, axis=-1)
    
    # Normalizar para [-1, 1]
    X = X.astype('float32')
    X = (X - X.min()) / (X.max() - X.min())  # [0, 1]
    X = X * 2 - 1  # [-1, 1]
    
    return X


def create_augmented_generators(X_train, y_train, X_val, y_val, batch_size):
    """Data augmentation intensivo para combater desbalanceamento."""
    
    # Augmentation agressivo para treino
    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.15,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=False,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator()
    
    train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_gen = val_datagen.flow(X_val, y_val, batch_size=batch_size, shuffle=False)
    
    return train_gen, val_gen


# =============================================================================
# CONSTRUÇÃO DO MODELO
# =============================================================================

def build_enhanced_model(input_shape, num_classes, dropout_rate=0.5):
    """Modelo com arquitetura aprimorada."""
    
    print("[MODEL] Carregando MobileNetV2 pré-treinada...")
    
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # FASE 1: Congelar tudo
    base_model.trainable = False
    
    inputs = keras.Input(shape=input_shape)
    
    # Base
    x = base_model(inputs, training=False)
    
    # Head customizado mais robusto
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(512, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs, outputs, name="EnhancedRespiratoryClassifier")
    
    return model, base_model


def compile_with_focal_loss(model, learning_rate):
    """Compila modelo com Focal Loss."""
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=FocalLoss(gamma=2.0, alpha=[0.1, 0.35, 0.55]),
        metrics=['accuracy']
    )
    
    print(f"[MODEL] Compilado com Focal Loss (gamma=2.0)")
    print(f"[MODEL] Alpha weights: Bronchitis=0.1, Normal=0.35, Pneumonia=0.55")


def unfreeze_model(model, base_model, num_layers):
    """Descongela últimas N camadas para fine-tuning."""
    
    base_model.trainable = True
    
    # Congelar todas exceto as últimas N
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    
    trainable_count = sum([1 for l in base_model.layers if l.trainable])
    print(f"[FINE-TUNING] {trainable_count} camadas descongeladas para fine-tuning")


# =============================================================================
# TREINAMENTO
# =============================================================================

def get_class_weights(y_train, class_names):
    """Calcula class weights agressivos."""
    
    unique, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    
    # Pesos inversamente proporcionais, mas amplificados
    weights = {}
    max_count = max(counts)
    
    for idx, count in zip(unique, counts):
        # Fórmula: peso = (max_count / count) com amplificação
        base_weight = max_count / count
        # Amplificar para classes muito minoritárias
        if base_weight > 5:
            weights[int(idx)] = base_weight * 1.5
        else:
            weights[int(idx)] = base_weight
    
    print(f"\n[CLASS WEIGHTS] Distribuição e pesos:")
    for idx, name in enumerate(class_names):
        count = counts[list(unique).index(idx)] if idx in unique else 0
        weight = weights.get(idx, 1.0)
        print(f"  - {name}: {count} amostras, peso = {weight:.2f}x")
    
    return weights


def train_two_phase(model, base_model, train_gen, val_gen, 
                    steps_per_epoch, val_steps, class_weights, model_path):
    """Treinamento em 2 fases: base congelada, depois fine-tuning."""
    
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    
    # === FASE 1: Base congelada ===
    print("\n" + "=" * 60)
    print("FASE 1: TREINAMENTO COM BASE CONGELADA")
    print("=" * 60)
    
    compile_with_focal_loss(model, EnhancedConfig.LEARNING_RATE_PHASE1)
    
    callbacks_phase1 = [
        callbacks.EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    ]
    
    history1 = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EnhancedConfig.EPOCHS_PHASE1,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=callbacks_phase1,
        class_weight=class_weights,
        verbose=1
    )
    
    print(f"\n[FASE 1] Melhor val_accuracy: {max(history1.history['val_accuracy']):.4f}")
    
    # === FASE 2: Fine-tuning ===
    print("\n" + "=" * 60)
    print("FASE 2: FINE-TUNING PROFUNDO")
    print("=" * 60)
    
    unfreeze_model(model, base_model, EnhancedConfig.UNFREEZE_LAYERS)
    compile_with_focal_loss(model, EnhancedConfig.LEARNING_RATE_PHASE2)
    
    callbacks_phase2 = [
        callbacks.ModelCheckpoint(
            str(model_path / "best_model_v2.keras"),
            monitor='val_accuracy', save_best_only=True
        ),
        callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-8)
    ]
    
    history2 = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=EnhancedConfig.EPOCHS_PHASE2,
        validation_data=val_gen,
        validation_steps=val_steps,
        callbacks=callbacks_phase2,
        class_weight=class_weights,
        verbose=1
    )
    
    print(f"\n[FASE 2] Melhor val_accuracy: {max(history2.history['val_accuracy']):.4f}")
    
    # Combinar históricos
    combined_history = {
        'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
        'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
        'loss': history1.history['loss'] + history2.history['loss'],
        'val_loss': history1.history['val_loss'] + history2.history['val_loss']
    }
    
    return combined_history


# =============================================================================
# AVALIAÇÃO
# =============================================================================

def evaluate_and_plot(model, X_test, y_test, class_names, history):
    """Avalia modelo e gera visualizações."""
    
    print("\n" + "=" * 60)
    print("AVALIAÇÃO FINAL")
    print("=" * 60)
    
    # Avaliar
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULTADO] Test Accuracy: {accuracy*100:.2f}%")
    print(f"[RESULTADO] Test Loss: {loss:.4f}")
    
    # Predições
    y_pred = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Relatório
    print("\n[CLASSIFICATION REPORT]")
    print("-" * 60)
    print(classification_report(y_test, y_pred_classes, target_names=class_names))
    
    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred_classes)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Matriz de Confusão (Accuracy: {accuracy*100:.1f}%)')
    plt.ylabel('Real')
    plt.xlabel('Predito')
    plt.tight_layout()
    plt.savefig('confusion_matrix_v2.png', dpi=150)
    print("[SALVO] confusion_matrix_v2.png")
    
    # Histórico
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history['accuracy'], label='Treino')
    axes[0].plot(history['val_accuracy'], label='Validação')
    axes[0].axvline(x=EnhancedConfig.EPOCHS_PHASE1-1, color='r', linestyle='--', label='Início Fine-tuning')
    axes[0].set_title('Accuracy')
    axes[0].legend()
    
    axes[1].plot(history['loss'], label='Treino')
    axes[1].plot(history['val_loss'], label='Validação')
    axes[1].axvline(x=EnhancedConfig.EPOCHS_PHASE1-1, color='r', linestyle='--', label='Início Fine-tuning')
    axes[1].set_title('Loss')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('training_history_v2.png', dpi=150)
    print("[SALVO] training_history_v2.png")
    
    return accuracy


def export_tflite(model, model_path):
    """Exporta modelo para TensorFlow Lite."""
    
    model_path = Path(model_path)
    
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    tflite_path = model_path / "model_v2.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"[SALVO] TFLite: {tflite_path} ({size_mb:.2f} MB)")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("TREINAMENTO APRIMORADO V2.0")
    print("Com Focal Loss + Fine-tuning Profundo")
    print("=" * 60)
    
    # 1. Carregar dados
    data = load_data(EnhancedConfig.DATA_PATH)
    
    X_train = prepare_data(data['X_train'])
    X_val = prepare_data(data['X_val'])
    X_test = prepare_data(data['X_test'])
    
    y_train = data['y_train']
    y_val = data['y_val']
    y_test = data['y_test']
    class_names = data['class_names']
    
    # 2. Generators
    train_gen, val_gen = create_augmented_generators(
        X_train, y_train, X_val, y_val, EnhancedConfig.BATCH_SIZE
    )
    
    steps_per_epoch = max(1, len(X_train) // EnhancedConfig.BATCH_SIZE)
    val_steps = max(1, len(X_val) // EnhancedConfig.BATCH_SIZE)
    
    # 3. Construir modelo
    model, base_model = build_enhanced_model(
        EnhancedConfig.INPUT_SHAPE,
        EnhancedConfig.NUM_CLASSES,
        EnhancedConfig.DROPOUT_RATE
    )
    
    model.summary()
    
    # 4. Class weights
    class_weights = get_class_weights(y_train, class_names)
    
    # 5. Treinar (2 fases)
    history = train_two_phase(
        model, base_model,
        train_gen, val_gen,
        steps_per_epoch, val_steps,
        class_weights,
        EnhancedConfig.MODEL_PATH
    )
    
    # 6. Avaliar
    accuracy = evaluate_and_plot(model, X_test, y_test, class_names, history)
    
    # 7. Exportar TFLite
    export_tflite(model, EnhancedConfig.MODEL_PATH)
    
    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO!")
    print(f"Accuracy Final: {accuracy*100:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
