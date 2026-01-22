#!/usr/bin/env python3
"""
=============================================================================
FASE 1: PRÉ-PROCESSAMENTO DE DADOS DE ÁUDIO PARA DETECÇÃO DE DOENÇAS RESPIRATÓRIAS
=============================================================================

Script de pré-processamento para detecção de Pneumonia e Bronquite através do som da tosse.
Desenvolvido para funcionar com o ICBHI Respiratory Sound Database ou datasets similares.

Autor: Projeto Escolar ISPI 2026
Versão: 1.0.0

INSTALAÇÃO DE DEPENDÊNCIAS:
----------------------------
pip install numpy pandas librosa scikit-learn scipy matplotlib soundfile

Ou usando requirements.txt:
pip install -r requirements.txt

ESTRUTURA ESPERADA DO DATASET:
------------------------------
data/
├── pneumonia/
│   ├── audio1.wav
│   └── audio2.wav
├── bronchitis/
│   ├── audio1.wav
│   └── audio2.wav
└── normal/
    ├── audio1.wav
    └── audio2.wav

USO:
----
python audio_preprocessing.py

Ou como módulo:
    from audio_preprocessing import preprocess_dataset
    preprocess_dataset("./data", "./processed_data")
"""

import os
import warnings
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import numpy as np
import pandas as pd
import librosa
import librosa.display
from scipy.signal import butter, filtfilt
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Suprimir warnings desnecessários
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURAÇÕES GLOBAIS
# =============================================================================

class AudioConfig:
    """Configurações centralizadas para processamento de áudio."""
    
    # Parâmetros de padronização
    TARGET_SAMPLE_RATE: int = 16000  # 16 kHz
    TARGET_DURATION: float = 5.0      # 5 segundos
    MONO: bool = True
    
    # Parâmetros do filtro Butterworth (Bandpass)
    LOW_FREQ: int = 100    # Frequência mínima (Hz)
    HIGH_FREQ: int = 4000  # Frequência máxima (Hz)
    FILTER_ORDER: int = 5   # Ordem do filtro
    
    # Parâmetros do Log-Mel Spectrogram
    N_MELS: int = 128       # Número de bandas Mel
    N_FFT: int = 2048       # Tamanho da FFT
    HOP_LENGTH: int = 512   # Hop length
    
    # Parâmetros de divisão do dataset
    TRAIN_RATIO: float = 0.70  # 70% para treino
    VAL_RATIO: float = 0.15    # 15% para validação
    TEST_RATIO: float = 0.15   # 15% para teste
    RANDOM_SEED: int = 42      # Seed para reprodutibilidade
    
    # Extensões de áudio suportadas
    AUDIO_EXTENSIONS: Tuple[str, ...] = ('.wav', '.mp3', '.flac', '.ogg')


# =============================================================================
# FUNÇÕES DE CARREGAMENTO E PADRONIZAÇÃO
# =============================================================================

def load_audio(file_path: str, target_sr: int = AudioConfig.TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """
    Carrega um arquivo de áudio e converte para mono com sample rate especificado.
    
    Args:
        file_path: Caminho para o arquivo de áudio.
        target_sr: Sample rate desejado (padrão: 16000 Hz).
    
    Returns:
        Tuple contendo (sinal de áudio como array NumPy, sample rate).
    """
    try:
        # Carregar áudio (mono=True força conversão para mono)
        audio, sr = librosa.load(file_path, sr=target_sr, mono=AudioConfig.MONO)
        return audio, sr
    except Exception as e:
        print(f"[ERRO] Falha ao carregar {file_path}: {e}")
        return None, None


def normalize_duration(
    audio: np.ndarray, 
    sr: int, 
    target_duration: float = AudioConfig.TARGET_DURATION
) -> np.ndarray:
    """
    Normaliza a duração do áudio para um valor fixo usando corte ou padding.
    
    Args:
        audio: Sinal de áudio como array NumPy.
        sr: Sample rate do áudio.
        target_duration: Duração desejada em segundos.
    
    Returns:
        Array de áudio com duração normalizada.
    """
    target_length = int(sr * target_duration)
    current_length = len(audio)
    
    if current_length > target_length:
        # Cortar o áudio (centralizado)
        start = (current_length - target_length) // 2
        audio = audio[start:start + target_length]
    elif current_length < target_length:
        # Preencher com zeros (padding simétrico)
        padding_total = target_length - current_length
        padding_left = padding_total // 2
        padding_right = padding_total - padding_left
        audio = np.pad(audio, (padding_left, padding_right), mode='constant')
    
    return audio


# =============================================================================
# FUNÇÕES DE LIMPEZA E FILTRAGEM
# =============================================================================

def butter_bandpass(
    lowcut: int, 
    highcut: int, 
    sr: int, 
    order: int = AudioConfig.FILTER_ORDER
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria coeficientes para filtro Butterworth bandpass.
    
    Args:
        lowcut: Frequência de corte inferior (Hz).
        highcut: Frequência de corte superior (Hz).
        sr: Sample rate do áudio.
        order: Ordem do filtro.
    
    Returns:
        Coeficientes (b, a) do filtro.
    """
    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist
    
    # Garantir que os valores estão no intervalo válido
    low = max(0.001, min(low, 0.999))
    high = max(0.001, min(high, 0.999))
    
    b, a = butter(order, [low, high], btype='band')
    return b, a


def apply_bandpass_filter(
    audio: np.ndarray, 
    sr: int,
    lowcut: int = AudioConfig.LOW_FREQ,
    highcut: int = AudioConfig.HIGH_FREQ,
    order: int = AudioConfig.FILTER_ORDER
) -> np.ndarray:
    """
    Aplica filtro Butterworth bandpass para remover ruído fora da faixa de interesse.
    
    Mantém frequências entre lowcut e highcut Hz (ideal para voz/tosse).
    
    Args:
        audio: Sinal de áudio como array NumPy.
        sr: Sample rate do áudio.
        lowcut: Frequência de corte inferior (padrão: 100 Hz).
        highcut: Frequência de corte superior (padrão: 4000 Hz).
        order: Ordem do filtro (padrão: 5).
    
    Returns:
        Áudio filtrado.
    """
    try:
        b, a = butter_bandpass(lowcut, highcut, sr, order)
        filtered_audio = filtfilt(b, a, audio)
        return filtered_audio
    except Exception as e:
        print(f"[AVISO] Filtragem falhou, retornando áudio original: {e}")
        return audio


def normalize_amplitude(audio: np.ndarray) -> np.ndarray:
    """
    Normaliza a amplitude do áudio para o intervalo [-1, 1].
    
    Args:
        audio: Sinal de áudio como array NumPy.
    
    Returns:
        Áudio com amplitude normalizada.
    """
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        return audio / max_val
    return audio


# =============================================================================
# FUNÇÕES DE EXTRAÇÃO DE FEATURES
# =============================================================================

def extract_log_mel_spectrogram(
    audio: np.ndarray,
    sr: int,
    n_mels: int = AudioConfig.N_MELS,
    n_fft: int = AudioConfig.N_FFT,
    hop_length: int = AudioConfig.HOP_LENGTH
) -> np.ndarray:
    """
    Extrai Log-Mel Spectrogram do áudio.
    
    Esta é a feature principal para treinar MobileNetV2 ou outras CNNs.
    
    Args:
        audio: Sinal de áudio como array NumPy.
        sr: Sample rate do áudio.
        n_mels: Número de bandas Mel (padrão: 128).
        n_fft: Tamanho da FFT (padrão: 2048).
        hop_length: Hop length (padrão: 512).
    
    Returns:
        Log-Mel Spectrogram como array 2D (n_mels x frames).
    """
    # Calcular Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=sr // 2  # Frequência máxima = Nyquist
    )
    
    # Converter para escala logarítmica (dB)
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    return log_mel_spec


def save_spectrogram_image(
    spectrogram: np.ndarray,
    output_path: str,
    sr: int = AudioConfig.TARGET_SAMPLE_RATE,
    hop_length: int = AudioConfig.HOP_LENGTH
) -> None:
    """
    Salva o espectrograma como uma imagem PNG.
    
    Args:
        spectrogram: Log-Mel Spectrogram como array 2D.
        output_path: Caminho para salvar a imagem.
        sr: Sample rate.
        hop_length: Hop length usado na extração.
    """
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        spectrogram,
        sr=sr,
        hop_length=hop_length,
        x_axis='time',
        y_axis='mel',
        cmap='viridis'
    )
    plt.colorbar(format='%+2.0f dB')
    plt.title('Log-Mel Spectrogram')
    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0.1)
    plt.close()


# =============================================================================
# FUNÇÕES DE PROCESSAMENTO EM LOTE
# =============================================================================

# =============================================================================
# CONFIGURAÇÃO DE CLASSES E BALANCEAMENTO
# =============================================================================

# Mapeamento de pastas originais para nomes finais de classes
CLASS_MAPPING = {
    'Pneumonia': 'Pneumonia',   # Manter nome
    'pneumonia': 'Pneumonia',   # Case-insensitive
    'Healthy': 'Normal',        # Saudável → Normal
    'COPD': 'Bronchitis',       # COPD → Bronchitis (para projeto escolar)
}

# Classes que serão utilizadas (ignorar outras)
TARGET_CLASSES = ['Pneumonia', 'Normal', 'Bronchitis']

# Limite de amostras por classe (None = usar todas disponíveis)
# NOTA: Agora usamos TODO o dataset e compensamos o desbalanceamento com Class Weights no treinamento
MAX_SAMPLES_PER_CLASS = {
    'Pneumonia': None,    # Usar todas disponíveis (~37)
    'Normal': None,       # Usar todas disponíveis (~35)
    'Bronchitis': None,   # Usar todas disponíveis (~800+) - compensado via class_weight
}


def discover_audio_files(input_path: str) -> Dict[str, List[str]]:
    """
    Descobre arquivos de áudio aplicando filtragem e balanceamento de classes.
    
    Implementa:
    - Filtragem: Apenas classes em TARGET_CLASSES são carregadas
    - Renomeação: COPD → Bronchitis, Healthy → Normal
    - Undersampling: Limita amostras conforme MAX_SAMPLES_PER_CLASS
    
    Args:
        input_path: Caminho para a pasta raiz do dataset.
    
    Returns:
        Dicionário {nome_classe_final: [lista_de_caminhos]}.
    """
    import random
    random.seed(AudioConfig.RANDOM_SEED)  # Reprodutibilidade
    
    input_path = Path(input_path)
    audio_files = {class_name: [] for class_name in TARGET_CLASSES}
    
    print("[INFO] Configuração de classes:")
    print(f"  - Classes alvo: {TARGET_CLASSES}")
    print(f"  - Limites de amostragem: {MAX_SAMPLES_PER_CLASS}")
    print()
    
    # Iterar sobre subpastas
    for class_folder in input_path.iterdir():
        if not class_folder.is_dir():
            continue
            
        original_name = class_folder.name
        
        # Verificar se esta pasta deve ser processada
        if original_name not in CLASS_MAPPING:
            print(f"[IGNORADO] Pasta '{original_name}' não está no mapeamento de classes")
            continue
        
        # Obter nome final da classe
        final_class_name = CLASS_MAPPING[original_name]
        
        if final_class_name not in TARGET_CLASSES:
            print(f"[IGNORADO] Classe '{final_class_name}' não está nas classes alvo")
            continue
        
        # Buscar arquivos de áudio
        files = []
        for ext in AudioConfig.AUDIO_EXTENSIONS:
            files.extend(class_folder.glob(f"*{ext}"))
        
        files = [str(f) for f in sorted(files)]
        
        if not files:
            continue
        
        # Aplicar undersampling se necessário
        max_samples = MAX_SAMPLES_PER_CLASS.get(final_class_name)
        original_count = len(files)
        
        if max_samples is not None and len(files) > max_samples:
            files = random.sample(files, max_samples)
            print(f"[UNDERSAMPLING] '{original_name}' → '{final_class_name}': {original_count} → {len(files)} arquivos")
        else:
            print(f"[INFO] '{original_name}' → '{final_class_name}': {len(files)} arquivos")
        
        # Adicionar ao dicionário final
        audio_files[final_class_name].extend(files)
    
    # Remover classes vazias e mostrar resumo
    audio_files = {k: v for k, v in audio_files.items() if v}
    
    print("\n[RESUMO] Dataset balanceado:")
    for class_name, files in audio_files.items():
        print(f"  - {class_name}: {len(files)} amostras")
    
    if not audio_files:
        print(f"[ERRO] Nenhum arquivo de áudio válido encontrado em {input_path}")
    
    return audio_files


def process_single_audio(file_path: str) -> Optional[np.ndarray]:
    """
    Processa um único arquivo de áudio: carrega, filtra e extrai features.
    
    Inclui tratamento robusto de erros para pular arquivos corrompidos.
    
    Args:
        file_path: Caminho para o arquivo de áudio.
    
    Returns:
        Log-Mel Spectrogram ou None se falhar.
    """
    try:
        # 1. Carregar e converter para mono/16kHz
        audio, sr = load_audio(file_path)
        if audio is None:
            return None
        
        # 2. Normalizar duração para 5 segundos
        audio = normalize_duration(audio, sr)
        
        # 3. Aplicar filtro bandpass (100Hz - 4000Hz)
        audio = apply_bandpass_filter(audio, sr)
        
        # 4. Normalizar amplitude
        audio = normalize_amplitude(audio)
        
        # 5. Extrair Log-Mel Spectrogram
        spectrogram = extract_log_mel_spectrogram(audio, sr)
        
        return spectrogram
        
    except Exception as e:
        print(f"[ERRO] Arquivo corrompido ou inválido, pulando: {Path(file_path).name} - {e}")
        return None


def process_dataset(audio_files: Dict[str, List[str]]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Processa todos os arquivos de áudio do dataset.
    
    Args:
        audio_files: Dicionário {classe: [arquivos]}.
    
    Returns:
        Tuple (X: features, y: labels numéricos, class_names: nomes das classes).
    """
    spectrograms = []
    labels = []
    class_names = sorted(audio_files.keys())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    total_files = sum(len(files) for files in audio_files.values())
    processed = 0
    
    print(f"\n[INFO] Processando {total_files} arquivos de áudio...")
    print(f"[INFO] Classes: {class_names}")
    print("-" * 60)
    
    for class_name, files in audio_files.items():
        for file_path in files:
            spectrogram = process_single_audio(file_path)
            
            if spectrogram is not None:
                spectrograms.append(spectrogram)
                labels.append(class_to_idx[class_name])
            
            processed += 1
            if processed % 10 == 0 or processed == total_files:
                print(f"[PROGRESSO] {processed}/{total_files} arquivos processados")
    
    # Converter para arrays NumPy
    X = np.array(spectrograms)
    y = np.array(labels)
    
    print(f"\n[INFO] Processamento concluído!")
    print(f"[INFO] Shape dos features (X): {X.shape}")
    print(f"[INFO] Shape dos labels (y): {y.shape}")
    
    return X, y, class_names


# =============================================================================
# FUNÇÕES DE DIVISÃO E SALVAMENTO
# =============================================================================

def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = AudioConfig.TRAIN_RATIO,
    val_ratio: float = AudioConfig.VAL_RATIO,
    test_ratio: float = AudioConfig.TEST_RATIO,
    random_seed: int = AudioConfig.RANDOM_SEED
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Divide o dataset em conjuntos de treino, validação e teste.
    
    Args:
        X: Features (espectrogramas).
        y: Labels.
        train_ratio: Proporção para treino (padrão: 0.70).
        val_ratio: Proporção para validação (padrão: 0.15).
        test_ratio: Proporção para teste (padrão: 0.15).
        random_seed: Seed para reprodutibilidade.
    
    Returns:
        Dicionário com dados divididos.
    """
    # Primeira divisão: Treino vs (Validação + Teste)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=(val_ratio + test_ratio),
        random_state=random_seed,
        stratify=y  # Manter proporção das classes
    )
    
    # Segunda divisão: Validação vs Teste
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test_ratio,
        random_state=random_seed,
        stratify=y_temp
    )
    
    splits = {
        'train': (X_train, y_train),
        'validation': (X_val, y_val),
        'test': (X_test, y_test)
    }
    
    print("\n[INFO] Divisão do dataset:")
    print(f"  - Treino:     {len(y_train)} amostras ({len(y_train)/len(y)*100:.1f}%)")
    print(f"  - Validação:  {len(y_val)} amostras ({len(y_val)/len(y)*100:.1f}%)")
    print(f"  - Teste:      {len(y_test)} amostras ({len(y_test)/len(y)*100:.1f}%)")
    
    return splits


def save_numpy_data(
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    output_path: str
) -> None:
    """
    Salva os dados processados em formato NumPy (.npy).
    
    Args:
        splits: Dicionário com dados divididos.
        class_names: Lista com nomes das classes.
        output_path: Caminho para pasta de saída.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Salvar cada split
    for split_name, (X, y) in splits.items():
        np.save(output_path / f"X_{split_name}.npy", X)
        np.save(output_path / f"y_{split_name}.npy", y)
        print(f"[SALVO] {split_name}: X_{split_name}.npy, y_{split_name}.npy")
    
    # Salvar mapeamento de classes
    np.save(output_path / "class_names.npy", np.array(class_names))
    
    # Criar arquivo de metadados
    metadata = {
        'sample_rate': AudioConfig.TARGET_SAMPLE_RATE,
        'duration': AudioConfig.TARGET_DURATION,
        'n_mels': AudioConfig.N_MELS,
        'n_fft': AudioConfig.N_FFT,
        'hop_length': AudioConfig.HOP_LENGTH,
        'classes': class_names,
        'train_samples': len(splits['train'][1]),
        'val_samples': len(splits['validation'][1]),
        'test_samples': len(splits['test'][1])
    }
    
    # Salvar metadados como texto
    with open(output_path / "metadata.txt", 'w') as f:
        f.write("METADATA DO DATASET PROCESSADO\n")
        f.write("=" * 40 + "\n\n")
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")
    
    print(f"\n[INFO] Dados salvos em: {output_path}")


def save_spectrogram_images(
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    output_path: str,
    max_images: int = 10
) -> None:
    """
    Salva alguns espectrogramas como imagens para visualização.
    
    Args:
        splits: Dicionário com dados divididos.
        class_names: Lista com nomes das classes.
        output_path: Caminho para pasta de saída.
        max_images: Número máximo de imagens por classe.
    """
    output_path = Path(output_path) / "spectrograms_preview"
    output_path.mkdir(parents=True, exist_ok=True)
    
    X_train, y_train = splits['train']
    
    for class_idx, class_name in enumerate(class_names):
        class_path = output_path / class_name
        class_path.mkdir(exist_ok=True)
        
        # Encontrar amostras desta classe
        indices = np.where(y_train == class_idx)[0][:max_images]
        
        for i, idx in enumerate(indices):
            img_path = class_path / f"{class_name}_{i+1}.png"
            save_spectrogram_image(X_train[idx], str(img_path))
        
        print(f"[IMAGENS] Classe '{class_name}': {len(indices)} espectrogramas salvos")


# =============================================================================
# FUNÇÃO PRINCIPAL
# =============================================================================

def preprocess_dataset(
    input_path: str,
    output_path: str,
    save_images: bool = True
) -> Dict[str, any]:
    """
    Função principal para pré-processar todo o dataset de áudio.
    
    Executa todas as etapas:
    1. Descoberta de arquivos de áudio organizados por classe
    2. Processamento (mono, 16kHz, 5s, filtro bandpass)
    3. Extração de Log-Mel Spectrograms
    4. Divisão em treino/validação/teste
    5. Salvamento em formato NumPy
    
    Args:
        input_path: Caminho para pasta com dados brutos (organizados por classe).
        output_path: Caminho para salvar dados processados.
        save_images: Se True, salva algumas imagens de espectrogramas para visualização.
    
    Returns:
        Dicionário com informações do processamento.
    
    Exemplo:
        >>> result = preprocess_dataset("./data", "./processed_data")
        >>> print(result['class_names'])
        ['bronchitis', 'normal', 'pneumonia']
    """
    print("=" * 60)
    print("FASE 1: PRÉ-PROCESSAMENTO DE DADOS DE ÁUDIO")
    print("=" * 60)
    print(f"\n[CONFIG] Sample Rate: {AudioConfig.TARGET_SAMPLE_RATE} Hz")
    print(f"[CONFIG] Duração: {AudioConfig.TARGET_DURATION} segundos")
    print(f"[CONFIG] Filtro: {AudioConfig.LOW_FREQ}Hz - {AudioConfig.HIGH_FREQ}Hz")
    print(f"[CONFIG] Mel Bands: {AudioConfig.N_MELS}")
    print(f"[CONFIG] FFT Size: {AudioConfig.N_FFT}")
    print(f"[CONFIG] Hop Length: {AudioConfig.HOP_LENGTH}")
    print()
    
    # 1. Descobrir arquivos
    print("[ETAPA 1/5] Descobrindo arquivos de áudio...")
    audio_files = discover_audio_files(input_path)
    
    if not audio_files:
        raise ValueError(f"Nenhum arquivo de áudio encontrado em {input_path}")
    
    # 2. Processar dataset
    print("\n[ETAPA 2/5] Processando áudios e extraindo features...")
    X, y, class_names = process_dataset(audio_files)
    
    # 3. Adicionar dimensão de canal para CNN (N, H, W, 1)
    X = X[..., np.newaxis]
    print(f"\n[INFO] Shape final para CNN: {X.shape} (N, n_mels, frames, channels)")
    
    # 4. Dividir dataset
    print("\n[ETAPA 3/5] Dividindo dataset...")
    splits = split_dataset(X, y)
    
    # 5. Salvar dados
    print("\n[ETAPA 4/5] Salvando dados processados...")
    save_numpy_data(splits, class_names, output_path)
    
    # 6. Salvar imagens de exemplo (opcional)
    if save_images:
        print("\n[ETAPA 5/5] Gerando imagens de visualização...")
        # Remover dimensão extra para visualização
        splits_for_viz = {k: (v[0][..., 0], v[1]) for k, v in splits.items()}
        save_spectrogram_images(splits_for_viz, class_names, output_path)
    
    print("\n" + "=" * 60)
    print("PRÉ-PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    
    return {
        'class_names': class_names,
        'X_shape': X.shape,
        'y_shape': y.shape,
        'splits': {k: (v[0].shape, v[1].shape) for k, v in splits.items()},
        'output_path': output_path
    }


# =============================================================================
# UTILITÁRIOS PARA CARREGAR DADOS PROCESSADOS
# =============================================================================

def load_processed_data(processed_path: str) -> Dict[str, any]:
    """
    Carrega os dados pré-processados salvos.
    
    Args:
        processed_path: Caminho para pasta com dados processados.
    
    Returns:
        Dicionário com X_train, y_train, X_val, y_val, X_test, y_test, class_names.
    
    Exemplo:
        >>> data = load_processed_data("./processed_data")
        >>> X_train, y_train = data['X_train'], data['y_train']
        >>> print(f"Treino: {X_train.shape}")
    """
    processed_path = Path(processed_path)
    
    data = {
        'X_train': np.load(processed_path / "X_train.npy"),
        'y_train': np.load(processed_path / "y_train.npy"),
        'X_val': np.load(processed_path / "X_validation.npy"),
        'y_val': np.load(processed_path / "y_validation.npy"),
        'X_test': np.load(processed_path / "X_test.npy"),
        'y_test': np.load(processed_path / "y_test.npy"),
        'class_names': np.load(processed_path / "class_names.npy", allow_pickle=True).tolist()
    }
    
    print("[INFO] Dados carregados:")
    print(f"  - Treino:     {data['X_train'].shape}")
    print(f"  - Validação:  {data['X_val'].shape}")
    print(f"  - Teste:      {data['X_test'].shape}")
    print(f"  - Classes:    {data['class_names']}")
    
    return data


# =============================================================================
# EXECUÇÃO COMO SCRIPT
# =============================================================================

if __name__ == "__main__":
    # Configurar caminhos (ajuste conforme sua estrutura)
    INPUT_PATH = "./data"           # Pasta com áudios organizados por classe
    OUTPUT_PATH = "./processed_data"  # Pasta para salvar dados processados
    
    # Verificar se a pasta de entrada existe
    if not os.path.exists(INPUT_PATH):
        print(f"[ERRO] Pasta de entrada não encontrada: {INPUT_PATH}")
        print("\nCrie a estrutura de pastas esperada:")
        print("  data/")
        print("  ├── pneumonia/")
        print("  ├── bronchitis/")
        print("  └── normal/")
        print("\nOu ajuste a variável INPUT_PATH no script.")
        exit(1)
    
    # Executar pré-processamento
    try:
        result = preprocess_dataset(INPUT_PATH, OUTPUT_PATH, save_images=True)
        
        print("\n" + "=" * 60)
        print("PRÓXIMOS PASSOS:")
        print("=" * 60)
        print("""
1. Verifique os espectrogramas gerados em:
   {}/spectrograms_preview/

2. Para carregar os dados no seu modelo:
   from audio_preprocessing import load_processed_data
   data = load_processed_data("{}")
   
   X_train = data['X_train']
   y_train = data['y_train']

3. Os dados estão prontos para treinar MobileNetV2:
   - Input shape: (batch, 128, 157, 1) para 5 segundos
   - Classes: {}
        """.format(OUTPUT_PATH, OUTPUT_PATH, result['class_names']))
        
    except Exception as e:
        print(f"\n[ERRO FATAL] {e}")
        import traceback
        traceback.print_exc()
        exit(1)
