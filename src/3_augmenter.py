#!/usr/bin/env python3
"""
Data Augmenter for Medical Text Classification Project
Augments data with Catalan and Spanish translations using Ollama
"""

import pandas as pd
import os
import sys
from pathlib import Path
import requests
import json
import time

class OllamaTranslator:
    def __init__(self, host="http://localhost:11434"):
        self.host = host
        self.session = requests.Session()
    
    def translate(self, text, target_language):
        """
        Translate text using Ollama with translategemma:27b model
        """
        # Map language codes to full names for the prompt
        lang_map = {
            'ca': 'Catalan',
            'es': 'Spanish'
        }
        
        if target_language not in lang_map:
            raise ValueError(f"Unsupported target language: {target_language}")
        
        target_lang_name = lang_map[target_language]
        
        prompt = f"Translate the following medical text to {target_lang_name}. Only provide the translation, no additional text:\n\n{text}"
        
        payload = {
            #"model": "translategemma:27b",
            "model": "translategemma:4b",
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = self.session.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            translation = result.get('response', '').strip()
            
            # Clean up the translation - remove quotes if present
            if translation.startswith('"') and translation.endswith('"'):
                translation = translation[1:-1]
            elif translation.startswith("'") and translation.endswith("'"):
                translation = translation[1:-1]
                
            return translation
            
        except requests.exceptions.RequestException as e:
            print(f"Error calling Ollama API: {e}")
            return None
        except json.JSONDecodeError as e:
            print(f"Error decoding Ollama response: {e}")
            return None

def augment_file(input_file):
    """
    Augment a single CSV file with translations
    
    Args:
        input_file (str): Name of the input CSV file in pre_training_neta/
    """
    # Construct input path
    input_path = Path("pre_training_neta") / input_file
    
    # Check if input file exists
    if not input_path.exists():
        print(f"Error: Input file {input_path} not found")
        return False
    
    # Read the CSV file
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        print(f"Error reading CSV file {input_path}: {e}")
        return False
    
    # Validate required columns
    required_columns = ['Literal', 'Code3']
    if not all(col in df.columns for col in required_columns):
        print(f"Error: Input file must contain columns: {required_columns}")
        print(f"Found columns: {list(df.columns)}")
        return False
    
    # Initialize translator
    translator = OllamaTranslator()
    
    # List to hold augmented rows
    augmented_rows = []
    
    # Process each row
    for idx, row in df.iterrows():
        literal = row['Literal']
        code3 = row['Code3']
        
        # Add original row if it's different from translations (we'll check later)
        augmented_rows.append({
            'Literal': literal,
            'Code3': code3
        })
        
        # Get Catalan translation
        cat_translation = translator.translate(literal, 'ca')
        if cat_translation and cat_translation.lower() != literal.lower():
            augmented_rows.append({
                'Literal': cat_translation,
                'Code3': code3
            })
        
        # Get Spanish translation
        esp_translation = translator.translate(literal, 'es')
        if esp_translation and esp_translation.lower() != literal.lower():
            augmented_rows.append({
                'Literal': esp_translation,
                'Code3': code3
            })
        
        # Small delay to avoid overwhelming the Ollama service
        time.sleep(0.1)
    
    # Create augmented dataframe
    augmented_df = pd.DataFrame(augmented_rows)
    
    # Remove duplicates (keeping first occurrence)
    augmented_df = augmented_df.drop_duplicates()
    
    # Create output directory
    output_dir = Path("pre_training_augmented")
    output_dir.mkdir(exist_ok=True)
    
    # Save augmented file
    output_path = output_dir / input_file
    augmented_df.to_csv(output_path, index=False)
    print(f"Augmented data saved to {output_path}")
    print(f"  Original rows: {len(df)}")
    print(f"  Augmented rows: {len(augmented_df)}")
    return True

def augment_all_files():
    """
    Augment all CSV files in pre_training_neta/
    """
    input_dir = Path("pre_training_neta")
    if not input_dir.exists():
        print(f"Error: Directory {input_dir} not found")
        return
    
    # Find all CSV files
    csv_files = list(input_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        return
    
    success_count = 0
    for csv_file in csv_files:
        if augment_file(csv_file.name):
            success_count += 1
    
    print(f"\nAugmentation complete: {success_count}/{len(csv_files)} files processed successfully")

def main():
    # For simplicity, we'll augment all files in pre_training_neta
    augment_all_files()

if __name__ == "__main__":
    main()
