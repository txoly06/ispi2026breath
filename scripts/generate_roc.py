#!/usr/bin/env python3
"""
Gera a curva ROC (grafico que mostra a qualidade do modelo).
Carrega o modelo treinado e calcula as metricas no conjunto de teste.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle
from pathlib import Path

# Caminhos
DATA_PATH = Path("./processed_data")
MODEL_PATH = Path("./models/best_model_v2.keras")
OUTPUT_PATH = Path("./outputs/graphs")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Precisa definir a Focal Loss pra carregar o modelo
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=None, num_classes=3, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.num_classes = num_classes
        if alpha is None:
            self.alpha = tf.constant([0.1, 0.35, 0.55], dtype=tf.float32)
        else:
            self.alpha = tf.constant(alpha, dtype=tf.float32)
    
    def call(self, y_true, y_pred):
        if len(y_true.shape) == 1 or y_true.shape[-1] != self.num_classes:
            y_true = tf.one_hot(tf.cast(y_true, tf.int32), self.num_classes)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1, keepdims=True)
        focal_weight = tf.pow(1 - p_t, self.gamma)
        alpha_weight = tf.reduce_sum(y_true * self.alpha, axis=-1, keepdims=True)
        focal_loss = alpha_weight * focal_weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma, 
            "alpha": self.alpha.numpy().tolist(), 
            "num_classes": self.num_classes
        })
        return config

def load_data():
    """Carrega os dados de teste."""
    X_test = np.load(DATA_PATH / "X_test.npy")
    y_test = np.load(DATA_PATH / "y_test.npy")
    
    # Mesma normalizacao do treino
    if X_test.shape[-1] == 1:
        X_test = np.repeat(X_test, 3, axis=-1)
    
    X_test = X_test.astype('float32')
    X_test = (X_test - X_test.min()) / (X_test.max() - X_test.min())
    X_test = X_test * 2 - 1
    
    return X_test, y_test

def plot_multiclass_roc(y_test, y_score, n_classes, class_names):
    """Plota a curva ROC pra cada classe."""
    # Transforma labels em one-hot
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    # Calcula ROC pra cada classe
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Micro-average
    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # Monta o grafico
    plt.figure(figsize=(10, 8))
    lw = 2
    
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=lw,
                 label='ROC curve of class {0} (area = {1:0.2f})'
                 ''.format(class_names[i], roc_auc[i]))

    plt.plot([0, 1], [0, 1], 'k--', lw=lw)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - Multi-Class')
    plt.legend(loc="lower right")
    
    output_file = OUTPUT_PATH / 'roc_curve.png'
    plt.savefig(output_file, dpi=300)
    print(f"Curva ROC salva em: {output_file}")

def main():
    print("Carregando dados...")
    X_test, y_test = load_data()
    
    print(f"Carregando modelo...")
    try:
        model = keras.models.load_model(MODEL_PATH, custom_objects={'FocalLoss': FocalLoss})
    except Exception as e:
        print(f"Erro: {e}")
        return

    print("Gerando predicoes...")
    y_score = model.predict(X_test)
    
    class_names = ['Bronchitis', 'Normal', 'Pneumonia']
    plot_multiclass_roc(y_test, y_score, n_classes=3, class_names=class_names)

if __name__ == "__main__":
    main()
