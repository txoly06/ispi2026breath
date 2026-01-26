#!/usr/bin/env python3
"""
Baixa o dataset COUGHVID do Zenodo.
Demora um pouco pq o arquivo eh grande (~1GB).
"""

import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

# Onde salvar
DATASET_URL = "https://zenodo.org/record/4498364/files/public_dataset.zip?download=1"
OUTPUT_DIR = Path("datasets/coughvid")
ZIP_FILE = OUTPUT_DIR / "public_dataset.zip"

def download_file(url, filename):
    """Baixa arquivo mostrando o progresso."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    progress_bar = tqdm(total=total_size, unit='iB', unit_scale=True)
    
    with open(filename, 'wb') as file:
        for data in response.iter_content(1024):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()
    
    if total_size != 0 and progress_bar.n != total_size:
        print("ERRO: Download falhou")
        return False
    return True

def main():
    print("=" * 50)
    print("BAIXANDO DATASET COUGHVID")
    print("=" * 50)
    
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Criou pasta {OUTPUT_DIR}")
    
    # Baixa se nao existir
    if not ZIP_FILE.exists():
        print(f"Baixando de {DATASET_URL}")
        print("Pode demorar uns minutos...")
        if not download_file(DATASET_URL, ZIP_FILE):
            return
        print("Download ok!")
    else:
        print(f"Ja existe: {ZIP_FILE}")

    # Extrai
    print("\nExtraindo...")
    try:
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            for file in tqdm(zip_ref.namelist(), desc="Extraindo"):
                zip_ref.extract(file, OUTPUT_DIR)
        print("Pronto! Dataset em datasets/coughvid/")
    except zipfile.BadZipFile:
        print("ERRO: Zip corrompido")

if __name__ == "__main__":
    main()
