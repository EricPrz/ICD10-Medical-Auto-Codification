import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm
import pickle
import wandb
import os

# ------------------------------------------------------------
# 1. FUNCIÓ DE MAPPING (primera lletra del codi)
# ------------------------------------------------------------
def mapping(code: str) -> str:
    return code[0]

# ------------------------------------------------------------
# 2. DATASET PERSONALITZAT
# ------------------------------------------------------------
class MedicalCodeDataset(torch.utils.data.Dataset):
    def __init__(self, dataFrame, tokenizer, max_length=128):
        self.data = dataFrame
        self.categories = sorted(self.data["mapped_code"].unique())
        self.category_to_id = {cat: i for i, cat in enumerate(self.categories)}
        self.id_to_category = {i: cat for cat, i in self.category_to_id.items()}
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = str(row["Literal"])
        label = self.category_to_id[row["mapped_code"]]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "text": text,
            "category": row["mapped_code"]
        }

# ------------------------------------------------------------
# 3. MODEL DE CLASSIFICACIÓ
# ------------------------------------------------------------
class MedicalTextClassifier(nn.Module):
    def __init__(self, model_name="google-bert/bert-base-multilingual-cased", num_classes=30):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

# ------------------------------------------------------------
# 4. FUNCIONS D'ENTRENAMENT I AVALUACIÓ
# ------------------------------------------------------------
def train_epoch(model, dataloader, optimizer, criterion, device, epoch, log_wandb):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Training Epoch {epoch}")):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if log_wandb and batch_idx % 50 == 0:
            wandb.log({
                "batch_loss": loss.item(),
                "learning_rate": optimizer.param_groups[0]['lr']
            })

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(dataloader), acc

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / len(dataloader), acc, macro_f1, weighted_f1

# ------------------------------------------------------------
# 5. ENTRENAMENT PRINCIPAL
# ------------------------------------------------------------
def train(args):
    # Configuració inicial
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usant dispositiu: {device}")

    # Carregar dades
    print("Carregant CSV...")
    df = pd.read_csv(args.data)[["Code", "Literal"]]
    df["mapped_code"] = df["Code"].apply(mapping)
    print(f"Total mostres: {len(df)}")
    print(f"Categories: {df['mapped_code'].nunique()}")

    # Partició train/test amb o sense estratificació
    stratify_col = df["mapped_code"] if args.stratify else None
    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        train_size=1 - args.test_size,
        stratify=stratify_col,
        random_state=42
    )

    # Tokenitzador
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")

    # Dataset
    train_dataset = MedicalCodeDataset(train_df, tokenizer, max_length=args.max_length)
    test_dataset = MedicalCodeDataset(test_df, tokenizer, max_length=args.max_length)

    # Guardar mappings
    with open(args.mappings, "wb") as f:
        pickle.dump({
            "id_to_category": train_dataset.id_to_category,
            "category_to_id": train_dataset.category_to_id,
            "categories": train_dataset.categories
        }, f)
    print(f"✅ Mappings guardats a {args.mappings}")

    num_classes = len(train_dataset.categories)

    # DataLoaders: possible WeightedRandomSampler
    if args.balanced_sampler:
        class_counts = train_df["mapped_code"].value_counts()
        sample_weights = [1.0 / class_counts[cls] for cls in train_df["mapped_code"]]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Pesos de classe per la pèrdua
    class_weight_tensor = None
    if args.class_weights:
        classes = np.array(list(train_dataset.category_to_id.keys()))
        class_weights = compute_class_weight('balanced', classes=classes, y=train_df["mapped_code"])
        class_weight_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

    # Model, optimitzador, scheduler, loss
    model = MedicalTextClassifier(num_classes=num_classes).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=args.scheduler_factor,
                                  patience=args.scheduler_patience)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)

    # WandB
    if args.wandb:
        wandb.init(project="medical-text-classifier", name=args.wandb_run_name, config=vars(args))

    # Entrenament
    best_val_loss = np.inf
    for epoch in range(args.epochs):
        print(f"\n🔵 Epoch {epoch+1}/{args.epochs}")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, epoch+1, args.wandb)
        val_loss, val_acc, macro_f1, weighted_f1 = evaluate(model, test_loader, criterion, device)

        if args.wandb:
            wandb.log({
                "epoch": epoch+1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "learning_rate": optimizer.param_groups[0]['lr']
            })

        scheduler.step(val_loss)

        print(f"📊 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"📊 Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.model_output)
            print(f"✅ Model guardat a {args.model_output} (val_loss = {val_loss:.4f})")

    # Avaluació final detallada
    print("\n🟢 AVALUACIÓ FINAL SOBRE TEST:")
    model.load_state_dict(torch.load(args.model_output))
    test_loss, test_acc, macro_f1, weighted_f1 = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Macro F1: {macro_f1:.4f}")

    # Classification report
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["label"].numpy())

    print("\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=train_dataset.categories, zero_division=0))

    if args.wandb:
        wandb.finish()

# ------------------------------------------------------------
# 6. PREDICCIÓ SOBRE NOUS TEXTES
# ------------------------------------------------------------
def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Carregar mappings
    with open(args.mappings, "rb") as f:
        mappings = pickle.load(f)
    id_to_category = mappings["id_to_category"]
    category_to_id = mappings["category_to_id"]

    # Carregar model
    num_classes = len(id_to_category)
    model = MedicalTextClassifier(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.eval()
    print(f"✅ Model carregat de {args.model}")

    # Carregar tokenitzador
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")

    # Llegir CSV d'entrada
    df_input = pd.read_csv(args.input)
    if "Literal" not in df_input.columns:
        raise ValueError("El fitxer d'entrada ha de tenir una columna 'Literal' amb els textos a predir.")

    predictions = []
    for text in tqdm(df_input["Literal"], desc="Predicció"):
        encoding = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )
        with torch.no_grad():
            input_ids = encoding["input_ids"].to(device)
            attention_mask = encoding["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            pred_id = torch.argmax(logits, dim=1).item()
        predictions.append(id_to_category[pred_id])

    df_input["y_category"] = predictions
    df_input.to_csv(args.output, index=False)
    print(f"✅ Prediccions guardades a {args.output}")

# ------------------------------------------------------------
# 7. PUNT D'ENTRADA AMB ARGPARSE
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Entrenament o predicció amb BERT per a codis mèdics")
    subparsers = parser.add_subparsers(dest="mode", required=True, help="Mode d'execució")

    # Subparser per a TRAIN
    train_parser = subparsers.add_parser("train", help="Entrenar el model")
    train_parser.add_argument("--data", type=str, default="./data/codification_data.csv", help="CSV amb columnes 'Code' i 'Literal'")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Proporció per a test (0.0-1.0)")
    train_parser.add_argument("--stratify", action="store_true", help="Usar estratificació en la partició train/test")
    train_parser.add_argument("--balanced-sampler", action="store_true", help="Usar WeightedRandomSampler per balancejar classes")
    train_parser.add_argument("--class-weights", action="store_true", help="Usar pesos de classe a la funció de pèrdua")
    train_parser.add_argument("--batch-size", type=int, default=128, help="Mida del batch")
    train_parser.add_argument("--epochs", type=int, default=25, help="Nombre d'èpoques")
    train_parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    train_parser.add_argument("--weight-decay", type=float, default=0.02, help="Weight decay")
    train_parser.add_argument("--max-length", type=int, default=128, help="Longitud màxima de tokenització")
    train_parser.add_argument("--scheduler-factor", type=float, default=0.5, help="Factor de reducció de lr")
    train_parser.add_argument("--scheduler-patience", type=int, default=3, help="Paciència del scheduler")
    train_parser.add_argument("--model-output", type=str, default="best_medical_classifier.pt", help="On guardar el model entrenat")
    train_parser.add_argument("--mappings", type=str, default="category_mappings.pkl", help="On guardar els mappings de categories")
    train_parser.add_argument("--wandb", action="store_true", help="Activar logging amb wandb")
    train_parser.add_argument("--wandb-run-name", type=str, default="bert-finetuning", help="Nom de la execució a wandb")

    # Subparser per a PREDICT
    predict_parser = subparsers.add_parser("predict", help="Predir codis per a nous textos")
    predict_parser.add_argument("--input", type=str, default="./data/leaderboard_data.csv", help="CSV d'entrada amb columna 'Literal'")
    predict_parser.add_argument("--output", type=str, default="./predictions.csv", help="CSV de sortida amb les prediccions")
    predict_parser.add_argument("--model", type=str, default="./best_medical_classifier.pt", help="Fitxer del model entrenat (.pt)")
    predict_parser.add_argument("--mappings", type=str, default="./category_mappings.pkl", help="Fitxer de mappings (.pkl)")

    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "predict":
        predict(args)

if __name__ == "__main__":
    main()
