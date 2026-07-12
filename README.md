# Medical Text Classification Pipeline

A comprehensive pipeline for classifying medical text phrases into categories using NLP techniques including translation augmentation, embedding generation, and KNN classification.

## Overview

This project implements an end-to-end pipeline for medical text classification that processes raw medical text data through several stages:
1. Data conversion and splitting
2. Text cleaning (accent removal, case normalization)
3. Data augmentation with multilingual translations
4. Embedding generation using state-of-the-art language models
5. KNN model training and evaluation
6. Inference on new unlabeled data

The pipeline is designed to work with medical text data in CSV format and leverages Ollama for translation and embedding generation tasks.

It also includes the implementation of two other pipelines. An ensemble of Linear, Tree and Neural Net model, and a BERT fine-tuning model.

## Results

We evaluated the three different approaches on the kaggle competition dataset.

| Model | Accuracy | Public Score | Private Score |
|-------|----------|--------------|---------------|
| Gemma Embedding + KNN | **63%** ✅ | **59.8%** ✅ | **60.6%** ✅ |
| Linear net. + Tree-based net. + Neural net. | 52% | 49.2% | 48.5% |
| BERT Embedding + Softmax | 59% | 52.1% | 49.8% |

**Key Takeaway:** The **Gemma Embedding + KNN** model consistently outperformed the other approaches across all evaluation metrics, achieving the highest accuracy, public score, and private score. This suggests that the Gemma embeddings capture more relevant features for this task compared to the other methods.

## Directory Structure

```
medical_text_classification/
├── initial_data/              # Input CSV files
│   ├── dades_*.csv           # Raw data files (Code,Literal format)
│   ├── icd_*.csv             # ICD data files (Code,D_P,Literal format)
│   └── inference_*.csv       # Unlabeled data for inference (Id,Literal format)
├── pre_training_data/        # Intermediate train/validation splits
├── pre_training_neta/        # Cleaned data (accents removed, lowercase)
├── pre_training_augmented/   # Data augmented with translations
├── training_embeddings/       # Generated embeddings (organized by model)
├── models/                   # Trained KNN models (organized by model name)
├── inference_results/        # Output predictions from inference
├── src/                      # Source code for all pipeline components
│   ├── 1_data_converter.py     # Stage 1: Data conversion
│   ├── 1b_icd_converter.py      # Stage 1b: ICD data conversion
│   ├── 2_cleaner.py            # Stage 2: Data cleaning
│   ├── 3_augmenter.py          # Stage 3: Data augmentation
│   ├── 4_embedding_generator.py # Stage 4: Embedding generation
│   ├── 5_model_trainer.py      # Stage 5: Model training
│   ├── 6_model_tester.py       # Stage 6: Model testing
│   └── 7_inferencer.py         # Stage 7: Inference
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Pipeline Stages

### Stage 1: Data Conversion
Converts raw data files to standardized format for processing.

**Files:**
- `src/1_data_converter.py`: Handles standard data files (dades_*.csv)
- `src/1b_icd_converter.py`: Handles ICD format data files (icd_*.csv)

**Input Format:**
- Standard: `Code,Literal`
- ICD: `Code,D_P,Literal` (uses Description field as Literal)

**Output Format:**
- `Literal,Code3` where `Code3` = first 3 characters of Code
- Split into training (80%) and validation (20%) sets
- Special handling: Files starting with `dades_nosplit_` skip validation split

**CLI Usage:**
```bash
python src/1_data_converter.py --input dades_example.csv --ratio 0.8
python src/1b_icd_converter.py --input icd_example.csv
```

### Stage 2: Data Cleaning
Normalizes text data by removing accents and converting to lowercase.

**File:** `src/2_cleaner.py`

**Processing:**
- Removes diacritical marks/accents using unidecode
- Converts all text to lowercase
- Preserves Code3 column unchanged

**Input:** All CSV files in `pre_training_data/`
**Output:** Cleaned CSV files in `pre_training_neta/` with same filenames

**CLI Usage:**
```bash
python src/2_cleaner.py
```

### Stage 3: Data Augmentation
Enhances dataset with translated versions of medical text.

**File:** `src/3_augmenter.py`

**Processing:**
- For each original text entry:
  1. Keeps original (if different from translations)
  2. Adds Catalan translation
  3. Adds Spanish translation
- Uses Ollama with `translategemma:27b` model for translations
- Skips adding translation if identical to original

**Input:** All CSV files in `pre_training_neta/`
**Output:** Augmented CSV files in `pre_training_augmented/` with same filenames

**CLI Usage:**
```bash
python src/3_augmenter.py
```

### Stage 4: Embedding Generation
Converts text to numerical vectors using language models.

**File:** `src/4_embedding_generator.py`

**Processing:**
- For each text entry:
  1. Generates embedding vector using Ollama
  2. Preserves associated Code3 label
- Uses Ollama with embedding model (default: `embeddinggemma:300m`)
- Output format: Each row contains embedding values followed by Code3 label

**Input:** All CSV files in `pre_training_augmented/`
**Output:** Embedding CSV files in `training_embeddings/<model_name>/` with same filenames

**CLI Usage:**
```bash
python src/4_embedding_generator.py --model embeddinggemma:300m
```

### Stage 5: Model Training
Trains KNN classifier on the generated embeddings.

**File:** `src/5_model_trainer.py`

**Processing:**
- Loads all training_*.csv files from `training_embeddings/<model_name>/`
- Concatenates all training data
- Trains KNeighborsClassifier (n_neighbors=5, weights='distance')
- Saves trained model to `models/<model_name>/knn_model.pkl`

**Input:** Training embedding files from `training_embeddings/<model_name>/`
**Output:** Trained KNN model in `models/<model_name>/knn_model.pkl`

**Returns:** List of files used, number of embeddings added, initial model size

**CLI Usage:**
```bash
python src/5_model_trainer.py --model embeddinggemma --clear-model
```
- `--clear-model`: Train from scratch (default: attempt to load existing model)

### Stage 6: Model Testing
Evaluates model performance on test data.

**File:** `src/6_model_tester.py`

**Processing:**
- Loads all test_*.csv files from `training_embeddings/<model_name>/`
- Loads trained model from `models/<model_name>/knn_model.pkl`
- Calculates F1-score (weighted) and accuracy
- Generates classification report
- Optionally displays confusion matrix (for ≤20 classes)

**Input:** Test embedding files from `training_embeddings/<model_name>/`
**Output:** Printed metrics (F1, accuracy, classification report, confusion matrix)

**CLI Usage:**
```bash
python src/6_model_tester.py --model embeddinggemma --show-confusion
```
- `--show-confusion`: Force display of confusion matrix regardless of class count

### Stage 7: Inference
Classifies new unlabeled medical text using the trained pipeline.

**File:** `src/7_inferencer.py`

**Processing:**
- Loads unlabeled data from `initial_data/inference_*.csv` (Id,Literal format)
- Cleans text (remove accents, lowercase)
- Generates embeddings using same embedding model used in training
- Loads appropriate trained KNN model
- Predicts Code3 labels for each entry
- Saves results with format: Id,Literal,Code3

**Input:** Unlabeled CSV file from `initial_data/` (Id,Literal format)
**Output:** Predictions CSV file in `inference_results/` (Id,Literal,Code3 format)

**CLI Usage:**
```bash
python src/7_inferencer.py --input inference_example.csv --model embeddinggemma
```

## Installation and Setup

### Prerequisites
1. Python 3.13+
2. Ollama service running locally (http://localhost:11434)
3. Required Ollama models:
   - `translategemma:4b` (for translation)
   - `embeddinggemma:300m` (for embeddings)

### Setup Instructions
1. Clone or download this repository
2. Navigate to the project directory
3. Create virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   .\.venv\Scripts\activate   # Windows
   ```
4. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Pull required Ollama models:
   ```bash
   #ollama pull translategemma:27b
   ollama pull translategemma:4b
   ollama pull embeddinggemma:300m
   ```

## Dependencies

Listed in `requirements.txt`:
- pandas: Data manipulation and analysis
- scikit-learn: KNN implementation and metrics
- numpy: Numerical operations
- unidecode: Accent removal
- requests: HTTP client for Ollama API
- ollama: Official Python client for Ollama
- matplotlib: Visualization (for confusion matrix)
- seaborn: Enhanced visualization (for confusion matrix)

## Configuration Options

### Data Converter
- `--input FILE`: Input CSV file in initial_data/ (required)
- `--ratio FLOAT`: Training ratio (default: 0.8 for 80% training, 20% validation)

### Embedding Generator
- `--model MODEL`: Ollama model for embeddings (default: embeddinggemma:300m)
- `--file FILE`: Process only this specific file (optional)

### Model Trainer
- `--model MODEL`: Name of embedding model (default: embeddinggemma)
- `--clear-model`: Train from scratch instead of loading existing model

### Model Tester
- `--model MODEL`: Name of embedding model (default: embeddinggemma)
- `--show-confusion`: Show confusion matrix regardless of class count

### Inferencer
- `--input FILE`: Input CSV file in initial_data/ (required, format: Id,Literal)
- `--model MODEL`: Name of embedding model used for training (default: embeddinggemma)

## Expected Inputs and Outputs

### Input Files
- `initial_data/dades_*.csv`: Code,Literal format
- `initial_data/icd_*.csv`: Code,D_P,Literal format  
- `initial_data/inference_*.csv`: Id,Literal format (for inference)

### Intermediate Outputs
- `pre_training_data/train_*.csv` and `val_*.csv`: Literal,Code3 format
- `pre_training_neta/*.csv`: Cleaned Literal,Code3 format
- `pre_training_augmented/*.csv`: Augmented Literal,Code3 format
- `training_embeddings/<model>/*.csv`: Embedding vectors + Code3 label

### Final Outputs
- `models/<model_name>/knn_model.pkl`: Trained KNN model
- `inference_results/*_predictions.csv`: Id,Literal,Code3 predictions

## Workflow Example

```bash
# 1. Convert raw data
python src/1_data_converter.py --input data_codification_data_example.csv --ratio 0.8
python src/1b_idc_converter.py --input data_icd_d_p_pairs_example.csv

# 2. Clean the data
python src/2_cleaner.py

# 3. Augment with translations
python src/3_augmenter.py

# 4. Generate embeddings
python src/4_embedding_generator.py --model embeddinggemma

# 5. Train the model
python src/5_model_trainer.py --model embeddinggemma --clear-model

# 6. Test the model
python src/6_model_tester.py --model embeddinggemma --show-confusion

# 7. Run inference on new data
python src/7_inferencer.py --input inference_patients.csv --model embeddinggemma
```

## Notes

- All processing steps preserve original data files
- Intermediate outputs are saved in clearly named directories
- Error handling includes validation of required columns and file existence
- The pipeline shows progress and results at each step via console output
- For the augmenter and embedding generator, the Ollama service must be running and accessible at http://localhost:11434
- Translation and embedding generation may take time depending on dataset size and model complexity
