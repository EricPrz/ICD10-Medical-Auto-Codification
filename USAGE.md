# Medical Text Classification Pipeline - Usage Guide

## Overview
This project provides a complete pipeline for classifying medical text phrases into categories using:
1. Data conversion and splitting
2. Text cleaning (accent removal, lowercase)
3. Data augmentation with translations (Catalan, Spanish)
4. Embedding generation using Ollama
5. KNN model training
6. Model testing and evaluation
7. Inference on unlabeled data

## Prerequisites
- Python 3.13+
- Ollama service running locally (http://localhost:11434)
- Required models pulled in Ollama:
  - `translategemma:4b` (for translation)
  - `embeddinggemma:300m` (for embeddings)
- Required Python packages (see requirements.txt)

## Directory Structure
```
initial_data/              # Input CSV files
pre_training_data/         # Intermediate train/validation splits
pre_training_neta/         # Cleaned data
pre_training_augmented/    # Augmented data with translations
training_embeddings/        # Generated embeddings (by model name)
models/                    # Trained KNN models (by model name)
inference_results/         # Output predictions
src/                       # Source code
```

## Usage

### Step 1: Convert Initial Data
Convert raw data files to training/validation format:
```bash
python src/1_data_converter.py --input dados_example.csv --ratio 0.8
```

For ICD format files:
```bash
python src/1b_icd_converter.py --input icd_example.csv
```

Special handling: Files starting with `dades_nosplit_` will not create validation files.

### Step 2: Clean Data
Remove accents and convert text to lowercase:
```bash
python src/2_cleaner.py
```
Processes all CSV files in `pre_training_data/` and saves to `pre_training_neta/`.

### Step 3: Augment Data
Add Catalan and Spanish translations using Ollama:
```bash
python src/3_augmenter.py
```
Processes all CSV files in `pre_training_neta/` and saves to `pre_training_augmented/`.

### Step 4: Generate Embeddings
Create text embeddings using Ollama:
```bash
python src/4_embedding_generator.py --model embeddinggemma
```
Processes all CSV files in `pre_training_augmented/` and saves to `training_embeddings/embeddinggemma/`.

### Step 5: Train Model
Train KNN classifier on the embeddings:
```bash
python src/5_model_trainer.py --model embeddinggemma --clear-model
```
- `--clear-model`: Train from scratch (default: try to load existing model)
- Saves model to `models/embeddinggemma/knn_model.pkl`

### Step 6: Test Model
Evaluate model performance on test data:
```bash
python src/6_model_tester.py --model embeddinggemma --show-confusion
```
- `--show-confusion`: Display confusion matrix (useful for <=20 classes)

### Step 7: Run Inference
Classify new unlabeled medical text:
```bash
python src/7_inferencer.py --input inference_example.csv --model embeddinggemma
```
Expects input format: `Id,Literal`
Outputs: `Id,Literal,Code3` in `inference_results/`

## Configuration
- Default split ratio: 80% training, 20% validation (adjustable with `--ratio`)
- Default embedding model: `embeddinggemma` (corresponds to `embeddinggemma:300m` in Ollama)
- Default translation model: `translategemma:4b`
- KNN parameters: n_neighbors=5, weights='distance'

## Notes
- All processing steps preserve the original data files
- Intermediate outputs are saved in clearly named directories
- Error handling includes validation of required columns and file existence
- Logging shows progress and results at each step
