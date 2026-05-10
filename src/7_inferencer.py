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
import pickle
from tqdm import tqdm
import json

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

def infer_file(input_file, model_name="embeddinggemma:300m"):
    """
    Perform inference on a single CSV file
    
    Args:
        input_file (str): Name of the input CSV file in initial_data/ (format: id,Literal)
        model_name (str): Name of the embedding model used for training (default: embeddinggemma:300m)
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
    succeeded_rows = []
    failed_count = 0
    
    print("Generating embeddings...")
    # Bucle ÚNIC: Fem l'embedding i ho guardem tot junt
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        literal_clean = row['Literal_clean']
        embedding = embedder.get_embedding(literal_clean, model_name)
        
        if embedding is None:
            print(f"Warning: Failed to get embedding for row {idx}, id: {row['id']}")
            failed_count += 1
            continue
            
        # Si funciona, guardem tant l'embedding com les metadades de la fila
        embeddings_list.append(embedding)
        succeeded_rows.append({
            'id': row['id'],
            'Literal': row['Literal']
        })
    
    if failed_count > 0:
        print(f"Warning: {failed_count} rows failed to generate embeddings and were skipped")
    
    if not embeddings_list:
        print("Error: No embeddings generated for inference")
        return False
    
    
    # Load the trained KNN model and Label Encoder
    models_dir = Path("models") / model_name
    model_path = models_dir / "knn_model.pkl"
    encoder_path = models_dir / "label_encoder.pkl"
    
    if not model_path.exists():
        print(f"Error: Model file {model_path} not found")
        return False
        
    if not encoder_path.exists():
        print(f"Error: Label encoder file {encoder_path} not found")
        return False
    
    try:
        model = joblib.load(model_path)
        print(f"Loaded model from {model_path}")
        
        # --- NOU: Carregar el Label Encoder ---
        with open(encoder_path, "rb") as f:
            le = pickle.load(f)
        print(f"Loaded label encoder from {encoder_path}")
    except Exception as e:
        print(f"Error loading model or encoder: {e}")
        return False
    
    # Convert embeddings to numpy array
    X = np.array(embeddings_list)
    # Make predictions
    try:
        y_pred_numeric = model.predict(X)
        y_pred = le.inverse_transform(y_pred_numeric)
    except Exception as e:
        print(f"Error making predictions: {e}")
        return False
    
    # ---------------------------------------------------------
    # Construir el DataFrame final
    # ---------------------------------------------------------
    results_df = pd.DataFrame(succeeded_rows)
    results_df['y_category'] = y_pred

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
    parser.add_argument('--model', type=str, default="embeddinggemma:300m",
                        help='Name of the embedding model used for training (default: embeddinggemma:300m)')
    
    args = parser.parse_args()
    
    infer_file(args.input, args.model)

if __name__ == "__main__":
    main()
