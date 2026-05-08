#!/usr/bin/env python3
"""
Embedding Generator for Medical Text Classification Project
Generates embeddings for text using Ollama
"""

import pandas as pd
import os
import sys
from pathlib import Path
import requests
import json
import numpy as np
import argparse
from tqdm import tqdm


class OllamaEmbedder:
    def __init__(self, host="http://localhost:11434"):
        self.host = host
        self.session = requests.Session()
    
    def get_embedding(self, text, model_name):
        """
        Get embedding for text using Ollama
        """
        payload = {
            "model": model_name,
            "prompt": text
        }
        
        try:
            response = self.session.post(
                f"{self.host}/api/embeddings",
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            embedding = result.get('embedding', [])
            
            return embedding
            
        except requests.exceptions.RequestException as e:
            print(f"Error calling Ollama API for embedding: {e}")
            return None
        except json.JSONDecodeError as e:
            print(f"Error decoding Ollama embedding response: {e}")
            return None

def generate_embeddings_for_file(input_file, model_name="embeddinggemma:300m"):
    """
    Generate embeddings for a single CSV file
    
    Args:
        input_file (str): Name of the input CSV file in pre_training_augmented/
        model_name (str): Ollama model to use for embeddings
    """
    # Construct input path
    input_path = Path("pre_training_augmented") / input_file
    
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
    
    # Initialize embedder
    embedder = OllamaEmbedder()
    
    # List to hold embeddings and labels
    embeddings_list = []
    labels_list = []
    
    # Process each row
    for idx, row in tqdm(df.iterrows(),desc="Processant CSV", total=len(df)):
        literal = row['Literal']
        label = row['Code3']
        
        # Get embedding
        embedding = embedder.get_embedding(literal, model_name)
        if embedding is None:
            print(f"Warning: Failed to get embedding for row {idx}, literal: {literal}")
            # Use zero vector as fallback? Or skip? We'll skip for now.
            continue
        
        embeddings_list.append(embedding)
        labels_list.append(label)
        
        # Small delay to avoid overwhelming the Ollama service
        # (commented out for now since we're not testing)
        # time.sleep(0.1)
    
    if not embeddings_list:
        print(f"No embeddings generated for {input_file}")
        return False
    
    # Create output directory
    model_dir = Path("training_embeddings") / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Save embeddings and labels
    # We'll save as CSV with each row: embedding_values...,label
    # But embeddings are lists of floats, so we need to flatten
    output_rows = []
    for emb, label in zip(embeddings_list, labels_list):
        row = emb + [label]
        output_rows.append(row)
    
    # Determine number of embedding dimensions
    if embeddings_list:
        emb_dim = len(embeddings_list[0])
        column_names = [f"emb_{i}" for i in range(emb_dim)] + ["Code3"]
        output_df = pd.DataFrame(output_rows, columns=column_names)
    else:
        print(f"No embeddings to save for {input_file}")
        return False
    
    # Save file
    output_filename = input_file  # Keep same name
    output_path = model_dir / output_filename
    output_df.to_csv(output_path, index=False)
    print(f"Embeddings saved to {output_path} ({len(output_df)} rows, {emb_dim} dimensions)")
    return True

def generate_embeddings_all_files(model_name="embeddinggemma:300m"):
    """
    Generate embeddings for all CSV files in pre_training_augmented/
    
    Args:
        model_name (str): Ollama model to use for embeddings
    """
    input_dir = Path("pre_training_augmented")
    if not input_dir.exists():
        print(f"Error: Directory {input_dir} not found")
        return
    
    # Find all CSV files
    csv_files = list(input_dir.glob("*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        return
    
    success_count = 0
    for csv_file in tqdm(csv_files, desc="Processant fitxers globals", unit="file"):
        if generate_embeddings_for_file(csv_file.name, model_name):
            success_count += 1
    
    print(f"\nEmbedding generation complete: {success_count}/{len(csv_files)} files processed successfully")

def main():
    parser = argparse.ArgumentParser(description='Generate embeddings for text data')
    parser.add_argument('--model', type=str, default="embeddinggemma:300m",
                        help='Ollama model to use for embeddings (default: embeddinggemma:300m)')
    parser.add_argument('--file', type=str, help='Process only this specific file (optional)')
    
    args = parser.parse_args()
    
    if args.file:
        generate_embeddings_for_file(args.file, args.model)
    else:
        generate_embeddings_all_files(args.model)

if __name__ == "__main__":
    main()
