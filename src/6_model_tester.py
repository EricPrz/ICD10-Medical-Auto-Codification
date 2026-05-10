#!/usr/bin/env python3
"""
Model Tester for Medical Text Classification Project
Tests KNN classifier on test embeddings
"""

import pandas as pd
import os
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
import joblib
import argparse
import itertools
from sklearn.preprocessing import LabelEncoder
import pickle

def test_model(model_name="embeddinggemma", show_confusion=False):
    """
    Test KNN model on test embeddings
    
    Args:
        model_name (str): Name of the embedding model used (default: embeddinggemma)
        show_confusion (bool): Whether to display confusion matrix
        
    Returns:
        dict: Dictionary containing f1_score, accuracy, and other metrics
    """
    # Construct paths
    embeddings_dir = Path("training_embeddings") / model_name
    models_dir = Path("models") / model_name
    
    # Check if embeddings directory exists
    if not embeddings_dir.exists():
        print(f"Error: Embeddings directory {embeddings_dir} not found")
        return {}
    
    # Find all test files (those starting with 'test_')
    test_files = list(embeddings_dir.glob("val_*.csv"))
    
    if not test_files:
        print(f"No test files found in {embeddings_dir}")
        return {}
    
    # Load and combine all test data
    all_embeddings = []
    all_labels = []
    files_used = []
    
    for file_path in test_files:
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
        print("No valid test data loaded")
        return {}
    
    # Combine all data
    X = np.vstack(all_embeddings)
    y_true = np.hstack(all_labels)
    
    total_embeddings = len(X)
    print(f"Total embeddings for testing: {total_embeddings}")
    
    # Load the trained model
    model_path = models_dir / "knn_model.pkl"
    if not model_path.exists():
        print(f"Error: Model file {model_path} not found")
        return {}
    
    try:
        model = joblib.load(model_path)
        print(f"Loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return {}
    
    # --- NOU: Carregar el Label Encoder perquè han de correspondre amb el model entrenat ---
    encoder_path = models_dir / "label_encoder.pkl"
    if not encoder_path.exists():
        print(f"Error: Label encoder file {encoder_path} not found")
        return {}
        
    try:
        with open(encoder_path, "rb") as f:
            le = pickle.load(f)
        print(f"Loaded label encoder from {encoder_path}")
    except Exception as e:
        print(f"Error loading label encoder: {e}")
        return {}

    # Make predictions
    try:
        y_pred_numeric = model.predict(X)
        # Traduïm els números als codis originals
        y_pred = le.inverse_transform(y_pred_numeric)
    except Exception as e:
        print(f"Error making predictions: {e}")
        return {}
    
    # Calculate metrics
    f1 = f1_score(y_true, y_pred, average='weighted')
    accuracy = accuracy_score(y_true, y_pred)
    
    print(f"\nTest Results:")
    print(f"  F1 Score (weighted): {f1:.4f}")
    print(f"  Accuracy: {accuracy:.4f}")
    
    # Show classification report
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred))
    
    # Show confusion matrix if requested and if reasonable number of classes
    if show_confusion:
        unique_labels = np.unique(y_true)
        n_classes = len(unique_labels)
        
        if n_classes <= 20:  # Threshold for showing confusion matrix
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            print(f"\nConfusion Matrix (classes: {list(unique_labels)}):")
            print(cm)
        else:
            print(f"\nSkipping confusion matrix: {n_classes} classes (threshold is 20)")
            print("Use --show-confusion flag to force display regardless of class count")
    
    return {
        'f1_score': f1,
        'accuracy': accuracy,
        'files_used': files_used,
        'num_embeddings': total_embeddings,
        'n_classes': len(np.unique(y_true))
    }

def main():
    parser = argparse.ArgumentParser(description='Test KNN model on test embeddings')
    parser.add_argument('--model', type=str, default="embeddinggemma",
                        help='Name of the embedding model (default: embeddinggemma)')
    parser.add_argument('--show-confusion', action='store_true',
                        help='Show confusion matrix regardless of number of classes')
    
    args = parser.parse_args()
    
    test_model(args.model, args.show_confusion)

if __name__ == "__main__":
    main()
