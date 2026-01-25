#!/usr/bin/env python3
"""
Script to organize ICBHI dataset files into folders by diagnosis.
Reads diagnostic.md and copies files from ICBHI_final_database to data/{diagnosis}/
"""

import os
import shutil
from pathlib import Path

# Paths
BASE_DIR = Path("/Users/nurityoliveiira/DevProjects/Gemini Projets/ISPI ENG.CON./ISPI2026")
DIAGNOSTIC_FILE = BASE_DIR / "diagnostic.md"
SOURCE_DIR = BASE_DIR / "ICBHI_final_database"
DATA_DIR = BASE_DIR / "data"

def parse_diagnostic_file():
    """Parse diagnostic.md and return a dict mapping patient_id -> diagnosis"""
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
    """Copy files from ICBHI_final_database to organized folders"""
    patient_diagnosis = parse_diagnostic_file()
    
    # Get all audio files (wav and txt)
    source_files = list(SOURCE_DIR.glob("*.wav")) + list(SOURCE_DIR.glob("*.txt"))
    
    # Filter out non-audio files
    source_files = [f for f in source_files if f.name[0].isdigit()]
    
    copied_count = 0
    skipped_count = 0
    
    for file_path in source_files:
        # Extract patient ID from filename (first part before underscore)
        filename = file_path.name
        patient_id = filename.split('_')[0]
        
        if patient_id in patient_diagnosis:
            diagnosis = patient_diagnosis[patient_id]
            dest_folder = DATA_DIR / diagnosis
            
            # Create folder if doesn't exist
            dest_folder.mkdir(parents=True, exist_ok=True)
            
            # Copy file
            dest_path = dest_folder / filename
            shutil.copy2(file_path, dest_path)
            copied_count += 1
        else:
            skipped_count += 1
    
    print(f"✅ Copied {copied_count} files")
    print(f"⚠️  Skipped {skipped_count} files (no matching patient ID in diagnostic)")
    
    # Print summary by folder
    print("\n📊 Summary by diagnosis:")
    for folder in sorted(DATA_DIR.iterdir()):
        if folder.is_dir():
            file_count = len(list(folder.glob("*")))
            print(f"   {folder.name}: {file_count} files")

if __name__ == "__main__":
    organize_files()
