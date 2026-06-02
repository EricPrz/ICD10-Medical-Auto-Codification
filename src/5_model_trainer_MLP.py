#!/usr/bin/env python3
"""
Model Trainer for Medical Text Classification Project
Trains KNN classifier on embeddings
"""

import pandas as pd
from pathlib import Path
import numpy as np
import joblib
import argparse
from sklearn.preprocessing import LabelEncoder
import pickle

from torch import nn

from tqdm import tqdm
import torch
import torch.nn
from torch.utils.data import TensorDataset, DataLoader
from models.model_MLP import MLP
from sklearn.utils.class_weight import compute_class_weight

def train_model_MLP(embeddings_model_name="embeddinggemma:300m", clear_model=False):
    """
    Train MLP model on training embeddings
    Args:
        model_name (str): Name of the embedding model used (default: embeddinggemma:300m)
        clear_model (bool): If True, train from scratch; if False, try to load existing model
    Returns:
        tuple: (list_of_files_used, num_embeddings_added, initial_model_size)
    """
    # Construct paths
    embeddings_dir = Path("training_embeddings") / embeddings_model_name
    models_dir = Path("models") / embeddings_model_name
    model_name="MLP_model"

    device="cuda"

    # Check if embeddings directory exists
    if not embeddings_dir.exists():
        print(f"Error: Embeddings directory {embeddings_dir} not found")
        return ([], 0, 0)
    # Find all training files (those starting with 'training_')
    training_files = list(embeddings_dir.glob("train_*.csv"))
    validation_files = list(embeddings_dir.glob("val_*.csv"))
    if not training_files or not validation_files:
        print(f"No training or validation files found in {embeddings_dir}")
        return ([], 0, 0)

    # Load and combine all training data
    all_embeddings = []
    all_labels = []
    files_used = []

    all_validation_embeddings = []
    all_validation_labels = []
    validation_files_used = []

    try:
        for file_path in training_files:

            df = pd.read_csv(file_path, low_memory=False)
            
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
            # Només 2 lletres labels = df[label_column].astype(str).values
            labels = df[label_column].astype(str).str[:1].values
            
            all_embeddings.append(embeddings)
            all_labels.append(labels)
            files_used.append(file_path.name)
            
            print(f"Loaded {len(embeddings)} embeddings from {file_path.name}")

        for file_path in validation_files:
            df = pd.read_csv(file_path, low_memory=False)

            # Check if file has the expected format (embedding columns + Code3)
            if len(df.columns) < 2:
                print(f"Warning: File {file_path} has insufficient columns, skipping")
                continue

            # Assume last column is Code3, all others are embedding features
            feature_columns = df.columns[:-1]  # All columns except last
            label_column = df.columns[-1]  # Last column

            if label_column != 'Code3':
                print(f"Warning: Expected last column to be 'Code3' in {file_path}, found '{label_column}'")
                # Continue anyway, assuming last column is the label

            # Extract features and labels
            embeddings = df[feature_columns].values
            #Només 2 lletres labels = df[label_column].astype(str).values
            labels = df[label_column].astype(str).str[:1].values
            all_validation_embeddings.append(embeddings)
            all_validation_labels.append(labels)
            validation_files_used.append(file_path.name)

            print(f"Loaded {len(embeddings)} embeddings from {file_path.name}")

    except Exception as e:
        print(f"Error loading file {file_path}: {e}")

    
    if not all_embeddings:
        print("No valid training data loaded")
        return ([], 0, 0)
    if not all_validation_embeddings:
        print("No valid validation data loaded")
        return ([], 0, 0)

    # Combine all data
    X = np.vstack(all_embeddings)
    labels = np.hstack(all_labels)

    X_val= np.vstack(all_validation_embeddings)
    labels_val = np.hstack(all_validation_labels)

    # Abans d'entrenar extreiem i guardem les etiquetes a números per al KNN
    le = LabelEncoder()
    totes_les_etiquetes = np.concatenate((labels, labels_val))
    le.fit_transform(totes_les_etiquetes)  # ["A00", "B01", "A00"] → [0, 1, 0]
    y = le.transform(labels)
    # Transformem també les etiquetes de validació (sense fer fit!)
    y_val = le.transform(labels_val)
    with open(models_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    # L'entrada de l'MLP seran les 1000 dimensions diferents de l'embedding. La sortida el número de classes que tenim.
    features_in=len(X[0])
    classes=len(le.classes_)

    
    total_embeddings = len(X)
    print(f"Total embeddings for training: {total_embeddings}")
    
    # Determine initial model size (if loading existing model)
    initial_size = 0
    model_path = models_dir / f"{model_name}.pkl"
    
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
    
    # Create and train MLP model
    # Using default parameters - can be adjusted as needed
    model = MLP(features_in=features_in, classes=classes).to(device)
    # 1. Inicialitzem un vector de pesos a 1.0 per a totes les classes (les 2253)
    weights_tensor = torch.ones(classes, dtype=torch.float32).to(device)

    # 2. Calculem els pesos només per a les classes d'entrenament (les 2195)
    classes_presents = np.unique(y)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes_presents, y=y)

    # 3. Inserim els pesos calculats a la seva posició correcta
    for idx, classe in enumerate(classes_presents):
        weights_tensor[classe] = class_weights[idx]

    # 4. Passem el tensor complet al criteri d'error
    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.1)

    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

    # BUCLE D'ENTRANAMENT
    # ==========================================
    # 1. VARIABLES D'EARLY STOPPING
    # ==========================================
    paciencia_limit = 50  # Nombre d'èpoques que esperarem abans de rendir-nos
    comptador_paciencia = 0
    millor_val_loss = float('inf')  # Inicialitzem a infinit perquè qualsevol loss serà millor

    epochs=50
    X = torch.from_numpy(X.astype(np.float32)).to(device)
    y = torch.tensor(y, dtype=torch.long, device=device)
    X_val = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_val = torch.tensor(y_val, dtype=torch.long, device=device)
    # 2. Creem els Datasets
    train_dataset = TensorDataset(X, y)
    val_dataset = TensorDataset(X_val, y_val)

    # 3. Creem els DataLoaders (paquets de 64 dades). L'entrenament s'ha de barrejar (shuffle=True)
    batch_size = 512
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    for epoch in tqdm(range(epochs)):
        # =========================================================
        # PUNT A: MODE ENTRENAMENT
        # =========================================================
        model.train()
        train_loss_acumulada = 0.0

        # Iterem sobre els paquets de dades
        for batch_X, batch_y in train_loader:
            # Enviem el paquet actual a la targeta gràfica
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()

            # Forward pass
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            # Backward pass
            loss.backward()
            optimizer.step()

            train_loss_acumulada += loss.item()

        # =========================================================
        # PUNT B: MODE AVALUACIÓ
        # =========================================================
        model.eval()
        val_loss_acumulada = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_X_val, batch_y_val in val_loader:
                batch_X_val, batch_y_val = batch_X_val.to(device), batch_y_val.to(device)

                outputs = model(batch_X_val)
                loss = criterion(outputs, batch_y_val)
                val_loss_acumulada += loss.item()

                _, predicted = torch.max(outputs.data, 1)
                total += batch_y_val.size(0)
                correct += (predicted == batch_y_val).sum().item()

        # Calculem les mètriques finals de l'època
        avg_val_loss = val_loss_acumulada / len(val_loader)
        val_accuracy = correct / total

        # Actualitzem el scheduler
        scheduler.step(avg_val_loss)

        print(f"\n--- ÈPOCA {epoch} FINALITZADA ---")
        print(f"Loss Entrenament: {train_loss_acumulada / len(train_loader):.4f}")
        print(f"Loss Validació: {avg_val_loss:.4f} | Accuracy Validació: {val_accuracy * 100:.2f}%\n")

        # Lògica d'Early Stopping
        if avg_val_loss < millor_val_loss:
            millor_val_loss = avg_val_loss
            comptador_paciencia = 0
            print(f"🌟 Nou millor model!")
            # Save the model
            try:
                joblib.dump(model, model_path)
                print(f"Model saved to {model_path}")
            except Exception as e:
                print(f"Error saving model: {e}")
                return (files_used, len(X), initial_size)

        else:
            comptador_paciencia += 1
            print(f"⚠️ Cap millora des de fa {comptador_paciencia} èpoques.")

        if comptador_paciencia >= paciencia_limit:
            print(f"\n🛑 EARLY STOPPING ACTIVAT! L'entrenament s'atura a l'època {epoch}.")
            break


    return (files_used, len(X), initial_size)

def main():
    parser = argparse.ArgumentParser(description='Train MLP model on embeddings')
    parser.add_argument('--embeddings_model', type=str, default="embeddinggemma:300m",
                        help='Name of the embedding model (default: embeddinggemma:300m)')
    parser.add_argument('--clear-model', action='store_true',
                        help='Train from scratch instead of loading existing model')
    
    args = parser.parse_args()
    
    files_used, num_embeddings, initial_size = train_model_MLP(args.embeddings_model, args.clear_model)
    
    print(f"\nTraining Summary:")
    print(f"  Embeddings Model: {args.embeddings_model}")
    print(f"  Model: MLP")
    print(f"  Files used: {files_used}")
    print(f"  Embeddings added: {num_embeddings}")
    if initial_size >= 0:
        print(f"  Initial model size: {initial_size} (trained from scratch)")
    else:
        print(f"  Initial model size: Loaded existing model and updated with new data")

if __name__ == "__main__":
    main()
