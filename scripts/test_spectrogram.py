#!/usr/bin/env python3
"""
Script de Validação Cruzada: Compara output do Librosa (Python) com o AudioPreprocessor (Dart)
Usa LIBROSA (mesma biblioteca do treinamento) para garantir consistência.
"""
import librosa
import numpy as np

# Usar um áudio de teste do dataset
TEST_AUDIO = "data/Bronchiolitis/216_1b1_Al_sc_Meditron.wav"

# Carregar áudio (mesmos parâmetros do treino - AudioConfig)
y, sr = librosa.load(TEST_AUDIO, sr=16000, duration=5.0)

# Padding/Truncate para 5 segundos exatos (80000 samples)
target_len = 80000
if len(y) < target_len:
    y = np.pad(y, (0, target_len - len(y)), mode='constant')
else:
    y = y[:target_len]

print(f"[Python/Librosa] Amostras de áudio: {len(y)}")
print(f"[Python/Librosa] Primeiros 5 valores do áudio: {y[:5]}")

# Gerar Mel Spectrogram (EXATAMENTE como no audio_preprocessing.py)
spec = librosa.feature.melspectrogram(
    y=y, 
    sr=sr, 
    n_mels=128,      # AudioConfig.N_MELS
    n_fft=2048,      # AudioConfig.N_FFT
    hop_length=512,  # AudioConfig.HOP_LENGTH
    center=True      # Default do librosa
)

print(f"\n[Python/Librosa] Shape do Mel Spectrogram (antes de dB): {spec.shape}")

# Converter para dB (EXATAMENTE como no audio_preprocessing.py)
spec_db = librosa.power_to_db(spec, ref=np.max)

print(f"[Python/Librosa] Shape final: {spec_db.shape}")
print(f"[Python/Librosa] Min: {spec_db.min():.4f}, Max: {spec_db.max():.4f}")

# VALORES DE REFERÊNCIA PARA COMPARAR COM DART
print("\n" + "="*60)
print("VALORES DE REFERÊNCIA (Comparar com Flutter/Dart)")
print("="*60)
print(f"\nPrimeiros 5 valores da linha 0 (mel bin 0):")
print(spec_db[0, :5])

print(f"\nPrimeiros 5 valores da linha 64 (mel bin 64):")
print(spec_db[64, :5])

print(f"\nPrimeiros 5 valores da linha 127 (mel bin 127):")
print(spec_db[127, :5])

# Também mostrar valores normalizados [-1, 1] como o modelo espera
print("\n" + "="*60)
print("VALORES NORMALIZADOS [-1, 1] (Como o modelo recebe)")
print("="*60)
min_val = spec_db.min()
max_val = spec_db.max()
spec_norm = 2 * (spec_db - min_val) / (max_val - min_val) - 1

print(f"\nPrimeiros 5 valores normalizados da linha 0:")
print(spec_norm[0, :5])

print(f"\nPrimeiros 5 valores normalizados da linha 64:")
print(spec_norm[64, :5])
