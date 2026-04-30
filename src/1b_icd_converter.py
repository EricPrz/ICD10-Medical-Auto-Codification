#!/usr/bin/env python3
"""
ICD Converter for Medical Text Classification Project
Converts ICD data files to training format
"""

import pandas as pd
import argparse
import os
import sys
from pathlib import Path

def convert_icd(input_file):
    """
    Convert ICD data file to training format
    
    Args:
        input_file (str): Name of the input CSV file in initial_data/
    """
    # Construct input path
    input_path = Path("initial_data") / input_file
    
    # Check if input file exists
    if not input_path.exists():
        print(f"Error: Input file {input_path} not found")
        sys.exit(1)
    
    # Read the CSV file
    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        sys.exit(1)
    
    # Validate required columns (adjust for actual column names in the example)
    # The example has: Code, D_P, Description
    # We'll use Description as Literal
    required_columns = ['Code', 'Description']
    if not all(col in df.columns for col in required_columns):
        print(f"Error: Input file must contain columns: {required_columns}")
        print(f"Found columns: {list(df.columns)}")
        sys.exit(1)
    
    # Create output directory
    output_dir = Path("pre_training_data")
    output_dir.mkdir(exist_ok=True)
    
    # Create output dataframe with Literal (from Description) and Code3
    output_df = pd.DataFrame({
        'Literal': df['Description'],
        'Code3': df['Code'].str[:3]
    })
    
    # Save training file
    output_filename = f"training_{input_file}"
    output_path = output_dir / output_filename
    output_df.to_csv(output_path, index=False)
    print(f"Saved training data to {output_path} ({len(output_df)} rows)")

def main():
    parser = argparse.ArgumentParser(description='Convert ICD data to training format')
    parser.add_argument('--input', required=True, help='Input CSV file in initial_data/')
    
    args = parser.parse_args()
    
    convert_icd(args.input)

if __name__ == "__main__":
    main()