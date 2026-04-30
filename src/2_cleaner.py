#!/usr/bin/env python3
"""
Data Cleaner for Medical Text Classification Project
Removes accents and converts text to lowercase in the Literal column
"""

import pandas as pd
import os
import sys
from pathlib import Path
from unidecode import unidecode

def clean_text(text):
    """
    Remove accents and convert to lowercase
    """
    if isinstance(text, str):
        # Remove accents and convert to lowercase
        return unidecode(text).lower()
    return text

def clean_file(input_file):
    """
    Clean a single CSV file
    
    Args:
        input_file (str): Name of the input CSV file in pre_training_data/
    """
    # Construct input path
    input_path = Path("pre_training_data") / input_file
    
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
    
    # Clean the Literal column
    df['Literal'] = df['Literal'].apply(clean_text)
    
    # Create output directory
    output_dir = Path("pre_training_neta")
    output_dir.mkdir(exist_ok=True)
    
    # Save cleaned file
    output_path = output_dir / input_file
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path} ({len(df)} rows)")
    return True

def clean_all_files():
    """
    Clean all CSV files in pre_training_data/
    """
    input_dir = Path("pre_training_data")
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
        if clean_file(csv_file.name):
            success_count += 1
    
    print(f"\nCleaning complete: {success_count}/{len(csv_files)} files processed successfully")

def main():
    # For simplicity, we'll clean all files in pre_training_data
    # In the future, we might want to accept a specific file as argument
    clean_all_files()

if __name__ == "__main__":
    main()