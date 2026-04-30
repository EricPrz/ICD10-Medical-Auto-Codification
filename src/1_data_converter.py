#!/usr/bin/env python3
"""
Data Converter for Medical Text Classification Project
Converts initial data files to training/validation format
"""

import pandas as pd
import argparse
import os
import sys
from pathlib import Path

def convert_data(input_file, ratio=0.8):
    """
    Convert initial data file to training/validation splits
    
    Args:
        input_file (str): Name of the input CSV file in initial_data/
        ratio (float): Training ratio (default 0.8 for 80% training, 20% validation)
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
    
    # Validate required columns
    required_columns = ['Code', 'Literal']
    if not all(col in df.columns for col in required_columns):
        print(f"Error: Input file must contain columns: {required_columns}")
        print(f"Found columns: {list(df.columns)}")
        sys.exit(1)
    
    # Check if this is a nosplit file (no validation split needed)
    is_nosplit = input_file.startswith('dades_nosplit_')
    
    # Create output directory
    output_dir = Path("pre_training_data")
    output_dir.mkdir(exist_ok=True)
    
    if is_nosplit:
        # For nosplit files, all data goes to training
        train_df = df.copy()
        # Create output dataframe with Literal and Code3 columns
        train_output = pd.DataFrame({
            'Literal': train_df['Literal'],
            'Code3': train_df['Code'].str[:3]
        })
        
        # Save training file
        output_filename = f"train_{input_file}"
        output_path = output_dir / output_filename
        train_output.to_csv(output_path, index=False)
        print(f"Saved training data to {output_path} ({len(train_output)} rows)")
        
    else:
        # Split data into training and validation
        # Shuffle the data
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Calculate split index
        split_idx = int(len(df_shuffled) * ratio)
        
        # Split the data
        train_df = df_shuffled[:split_idx]
        val_df = df_shuffled[split_idx:]
        
        # Create output dataframes
        train_output = pd.DataFrame({
            'Literal': train_df['Literal'],
            'Code3': train_df['Code'].str[:3]
        })
        
        val_output = pd.DataFrame({
            'Literal': val_df['Literal'],
            'Code3': val_df['Code'].str[:3]
        })
        
        # Save files
        train_filename = f"train_{input_file}"
        val_filename = f"val_{input_file}"
        
        train_path = output_dir / train_filename
        val_path = output_dir / val_filename
        
        train_output.to_csv(train_path, index=False)
        val_output.to_csv(val_path, index=False)
        
        print(f"Saved training data to {train_path} ({len(train_output)} rows)")
        print(f"Saved validation data to {val_path} ({len(val_output)} rows)")

def main():
    parser = argparse.ArgumentParser(description='Convert initial data to training/validation format')
    parser.add_argument('--input', required=True, help='Input CSV file in initial_data/')
    parser.add_argument('--ratio', type=float, default=0.8, 
                        help='Training ratio (default: 0.8 for 80%% training, 20%% validation)')
    
    args = parser.parse_args()
    
    # Validate ratio
    if not 0 < args.ratio < 1:
        print("Error: Ratio must be between 0 and 1")
        sys.exit(1)
    
    convert_data(args.input, args.ratio)

if __name__ == "__main__":
    main()