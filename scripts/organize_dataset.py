#!/usr/bin/env python3
"""
Organiza os arquivos do dataset ICBHI em pastas por diagnostico.
Le o diagnostic.md e copia os audios pra data/{diagnostico}/
"""

import os
import shutil
from pathlib import Path

# Caminhos
BASE_DIR = Path("/Users/nurityoliveiira/DevProjects/Gemini Projets/ISPI ENG.CON./ISPI2026")
DIAGNOSTIC_FILE = BASE_DIR / "docs" / "diagnostic.md"  # Mapeamento paciente -> doenca
SOURCE_DIR = BASE_DIR / "datasets" / "icbhi"           # Audios originais do ICBHI
DATA_DIR = BASE_DIR / "data"                            # Saida organizada por pasta

def parse_diagnostic_file():
    """Le o arquivo de diagnostico e monta um dicionario paciente -> doenca."""
    patient_diagnosis = {}
    
    with open(DIAGNOSTIC_FILE, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) == 2:
                patient_id = parts[0].strip()
                diagnosis = parts[1].strip()
                patient_diagnosis[patient_id] = diagnosis
    
    return patient_diagnosis

def organize_files():
    """Copia os arquivos organizando por pasta de diagnostico."""
    patient_diagnosis = parse_diagnostic_file()
    
    # Pega todos os arquivos de audio
    source_files = list(SOURCE_DIR.glob("*.wav")) + list(SOURCE_DIR.glob("*.txt"))
    source_files = [f for f in source_files if f.name[0].isdigit()]
    
    copied = 0
    skipped = 0
    
    for file_path in source_files:
        # ID do paciente eh o comeco do nome do arquivo
        filename = file_path.name
        patient_id = filename.split('_')[0]
        
        if patient_id in patient_diagnosis:
            diagnosis = patient_diagnosis[patient_id]
            dest_folder = DATA_DIR / diagnosis
            dest_folder.mkdir(parents=True, exist_ok=True)
            
            shutil.copy2(file_path, dest_folder / filename)
            copied += 1
        else:
            skipped += 1
    
    print(f"Copiou {copied} arquivos")
    print(f"Pulou {skipped} (sem diagnostico)")
    
    # Resumo
    print("\nResumo por pasta:")
    for folder in sorted(DATA_DIR.iterdir()):
        if folder.is_dir():
            count = len(list(folder.glob("*")))
            print(f"  {folder.name}: {count} arquivos")

if __name__ == "__main__":
    organize_files()
