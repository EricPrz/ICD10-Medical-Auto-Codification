#!/usr/bin/env python3
"""
Inferencer for Medical Text Classification Project
Performs inference on unlabeled medical text using trained KNN model
"""

import pandas as pd
import os
import sys
from pathlib import Path
import numpy as np
import joblib
import argparse
from unidecode import unidecode
import requests

# Reuse the OllamaEmbedder from embedding_generator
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

def clean_text(text):
    """
    Remove accents and convert to lowercase (same as cleaner)
    """
    if isinstance(text, str):
        return unidecode(text).lower()
    return text

def infer_file(input_file, model_name="embeddinggemma"):
    """
    Perform inference on a single CSV file
    
    Args:
        input_file (str): Name of the input CSV file in initial_data/ (format: id,Literal)
        model_name (str): Name of the embedding model used for training (default: embeddinggemma)
    """
    # Construct input path
    input_path = Path("initial_data") / input_file
    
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
    required_columns = ['id', 'Literal']
    if not all(col in df.columns for col in required_columns):
        print(f"Error: Input file must contain columns: {required_columns}")
        print(f"Found columns: {list(df.columns)}")
        return False
    
    # Clean the Literal column (remove accents, lowercase)
    df['Literal_clean'] = df['Literal'].apply(clean_text)
    
    # Initialize embedder
    embedder = OllamaEmbedder()
    
    # Get embeddings for cleaned literals
    embeddings_list = []
    failed_count = 0
    
    for idx, row in df.iterrows():
        literal_clean = row['Literal_clean']
        embedding = embedder.get_embedding(literal_clean, model_name)
        if embedding is None:
            print(f"Warning: Failed to get embedding for row {idx}, id: {row['id']}")
            failed_count += 1
            # We'll skip this row and continue, but we could also use a zero vector
            # For now, we'll skip and then remove the row later
            continue
        embeddings_list.append(embedding)
    
    if failed_count > 0:
        print(f"Warning: {failed_count} rows failed to generate embeddings and will be skipped")
    
    if not embeddings_list:
        print("Error: No embeddings generated for inference")
        return False
    
    # Convert embeddings to numpy array
    X = np.array(embeddings_list)
    
    # Load the trained KNN model
    model_path = Path("models") / model_name / "knn_model.pkl"
    if not model_path.exists():
        print(f"Error: Model file {model_path} not found")
        return False
    
    try:
        model = joblib.load(model_path)
        print(f"Loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
    
    # Make predictions
    try:
        y_pred = model.predict(X)
    except Exception as e:
        print(f"Error making predictions: {e}")
        return False
    
    # Create results dataframe
    # We need to align the predictions with the rows that succeeded
    # We'll create a new dataframe with the original id and Literal, and the predicted Code3
    # Only for rows that succeeded in embedding generation
    succeeded_indices = [i for i in range(len(df)) if i not in 
                         [idx for idx, row in df.iterrows() if embedder.get_embedding(row['Literal_clean'], model_name) is None]]
    # But we didn't store the indices of failures. Let's redo: we'll keep track during the loop.
    
    # Instead, let's redo the loop to keep track of succeeded rows
    # We'll do this more efficiently by storing the succeeded rows during the embedding loop.
    
    # Actually, let's change the approach: we'll build a list of succeeded rows and their embeddings.
    
    # We'll redo the embedding collection but this time keep the row index.
    # Since the dataset is likely small, we can do this.
    
    # Reset
    embeddings_list = []
    succeeded_rows = []  # list of (index, id, Literal)
    
    for idx, row in df.iterrows():
        literal_clean = row['Literal_clean']
        embedding = embedder.get_embedding(literal_clean, model_name)
        if embedding is None:
            print(f"Warning: Failed to get embedding for row {idx}, id: {row['id']}")
            continue
        embeddings_list.append(embedding)
        succeeded_rows.append((idx, row['id'], row['Literal']))
    
    if not embeddings_list:
        print("Error: No embeddings generated for inference")
        return False
    
    X = np.array(embeddings_list)
    y_pred = model.predict(X)
    
    # Build results dataframe
    results_data = []
    for i, (orig_idx, id_val, literal_val) in enumerate(succeeded_rows):
        results_data.append({
            'id': id_val,
            'Literal': literal_val,
            'Code3': y_pred[i]
        })
    
    results_df = pd.DataFrame(results_data)
    
    # Create output directory
    output_dir = Path("inference_results")
    output_dir.mkdir(exist_ok=True)
    
    # Save results
    output_filename = f"{Path(input_file).stem}_predictions.csv"
    output_path = output_dir / output_filename
    results_df.to_csv(output_path, index=False)
    print(f"Inference results saved to {output_path} ({len(results_df)} rows)")
    return True

def main():
    parser = argparse.ArgumentParser(description='Perform inference on unlabeled medical text')
    parser.add_argument('--input', required=True, help='Input CSV file in initial_data/ (format: id,Literal)')
    parser.add_argument('--model', type=str, default="embeddinggemma",
                        help='Name of the embedding model used for training (default: embeddinggemma)')
    
    args = parser.parse_args()
    
    infer_file(args.input, args.model)

if __name__ == "__main__":
    main()
