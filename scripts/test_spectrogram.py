#!/usr/bin/env python3
"""
Testa se o espectrograma do Python bate com o do Dart.
Gera valores de referencia pra comparar.
"""
import librosa
import numpy as np

# Audio de teste
TEST_AUDIO = "data/Bronchiolitis/216_1b1_Al_sc_Meditron.wav"

# Carrega audio em 16kHz, 5 segundos
y, sr = librosa.load(TEST_AUDIO, sr=16000, duration=5.0)

# Ajusta pra ter exatamente 80000 amostras
target_len = 80000
if len(y) < target_len:
    y = np.pad(y, (0, target_len - len(y)), mode='constant')
else:
    y = y[:target_len]

print(f"Amostras: {len(y)}")
print(f"Primeiros 5: {y[:5]}")

# Gera o espectrograma (mesmos parametros do treino)
spec = librosa.feature.melspectrogram(
    y=y, 
    sr=sr, 
    n_mels=128,
    n_fft=2048,
    hop_length=512,
    center=True
)

print(f"\nShape antes de converter pra dB: {spec.shape}")

# Converte pra decibeis
spec_db = librosa.power_to_db(spec, ref=np.max)

print(f"Shape final: {spec_db.shape}")
print(f"Min: {spec_db.min():.4f}, Max: {spec_db.max():.4f}")

# Valores pra comparar com o Dart
print("\n" + "=" * 50)
print("COMPARAR ESSES VALORES COM O DART")
print("=" * 50)
print(f"\nLinha 0: {spec_db[0, :5]}")
print(f"Linha 64: {spec_db[64, :5]}")
print(f"Linha 127: {spec_db[127, :5]}")

# Normalizado como o modelo recebe
min_val = spec_db.min()
max_val = spec_db.max()
spec_norm = 2 * (spec_db - min_val) / (max_val - min_val) - 1

print("\nNormalizado [-1, 1]:")
print(f"Linha 0: {spec_norm[0, :5]}")
print(f"Linha 64: {spec_norm[64, :5]}")
