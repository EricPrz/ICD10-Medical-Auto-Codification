#!/usr/bin/env python3
"""
Model Trainer for Medical Text Classification Project
Trains KNN classifier on embeddings
"""

from operator import le

import pandas as pd
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib
import argparse
from sklearn.preprocessing import LabelEncoder
import pickle

def train_model(model_name="embeddinggemma:300m", clear_model=False):
    """
    Train KNN model on training embeddings
    
    Args:
        model_name (str): Name of the embedding model used (default: embeddinggemma:300m)
        clear_model (bool): If True, train from scratch; if False, try to load existing model
        
    Returns:
        tuple: (list_of_files_used, num_embeddings_added, initial_model_size)
    """
    # Construct paths
    embeddings_dir = Path("training_embeddings") / model_name
    models_dir = Path("models") / model_name
    
    # Check if embeddings directory exists
    if not embeddings_dir.exists():
        print(f"Error: Embeddings directory {embeddings_dir} not found")
        return ([], 0, 0)
    
    # Find all training files (those starting with 'training_')
    training_files = list(embeddings_dir.glob("train_*.csv"))
    
    if not training_files:
        print(f"No training files found in {embeddings_dir}")
        return ([], 0, 0)
    
    # Load and combine all training data
    all_embeddings = []
    all_labels = []
    files_used = []
    
    for file_path in training_files:
        try:
            df = pd.read_csv(file_path)
            
            # Check if file has the expected format (embedding columns + Code3)
            if len(df.columns) < 2:
                print(f"Warning: File {file_path} has insufficient columns, skipping")
                continue
            
            # Assume last column is Code3, all others are embedding features
            feature_columns = df.columns[:-1]  # All columns except last
            label_column = df.columns[-1]      # Last column
            
            if label_column != 'Code3':
                print(f"Warning: Expected last column to be 'Code3' in {file_path}, found '{label_column}'")
                # Continue anyway, assuming last column is the label
            
            # Extract features and labels
            embeddings = df[feature_columns].values
            labels = df[label_column].astype(str).values
            
            all_embeddings.append(embeddings)
            all_labels.append(labels)
            files_used.append(file_path.name)
            
            print(f"Loaded {len(embeddings)} embeddings from {file_path.name}")
            
        except Exception as e:
            print(f"Error loading file {file_path}: {e}")
            continue
    
    if not all_embeddings:
        print("No valid training data loaded")
        return ([], 0, 0)
    
    # Combine all data
    X = np.vstack(all_embeddings)
    labels = np.hstack(all_labels)

    # Abans d'entrenar extreiem i guardem les etiquetes a números per al KNN
    le = LabelEncoder()
    y = le.fit_transform(labels)  # ["A00", "B01", "A00"] → [0, 1, 0]
    with open(models_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    
    total_embeddings = len(X)
    print(f"Total embeddings for training: {total_embeddings}")
    
    # Determine initial model size (if loading existing model)
    initial_size = 0
    model_path = models_dir / "knn_model.pkl"
    
    if not clear_model and model_path.exists():
        try:
            # Load existing model to get initial size
            existing_model = joblib.load(model_path)
            # For KNN, we can't easily get the number of training points from the model
            # We'll set initial_size to -1 to indicate we loaded an existing model
            initial_size = -1
            print(f"Loaded existing model from {model_path}")
        except Exception as e:
            print(f"Could not load existing model: {e}")
            initial_size = 0
    else:
        # Create models directory if it doesn't exist
        models_dir.mkdir(parents=True, exist_ok=True)
    
    # Create and train KNN model
    # Using default parameters - can be adjusted as needed
    knn_model = KNeighborsClassifier(n_neighbors=5, weights='distance')
    
    try:
        knn_model.fit(X, y)
        print(f"KNN model trained successfully with {len(X)} samples")
    except Exception as e:
        print(f"Error training KNN model: {e}")
        return (files_used, 0, initial_size)
    
    # Save the model
    try:
        joblib.dump(knn_model, model_path)
        print(f"Model saved to {model_path}")
    except Exception as e:
        print(f"Error saving model: {e}")
        return (files_used, len(X), initial_size)
    
    return (files_used, len(X), initial_size)

def main():
    parser = argparse.ArgumentParser(description='Train KNN model on embeddings')
    parser.add_argument('--model', type=str, default="embeddinggemma:300m",
                        help='Name of the embedding model (default: embeddinggemma:300m)')
    parser.add_argument('--clear-model', action='store_true',
                        help='Train from scratch instead of loading existing model')
    
    args = parser.parse_args()
    
    files_used, num_embeddings, initial_size = train_model(args.model, args.clear_model)
    
    print(f"\nTraining Summary:")
    print(f"  Model: {args.model}")
    print(f"  Files used: {files_used}")
    print(f"  Embeddings added: {num_embeddings}")
    if initial_size >= 0:
        print(f"  Initial model size: {initial_size} (trained from scratch)")
    else:
        print(f"  Initial model size: Loaded existing model and updated with new data")

if __name__ == "__main__":
    main()
