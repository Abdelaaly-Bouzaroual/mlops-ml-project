import argparse
import yaml
import joblib
import json
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline

# Import our custom modules
from src.data import load_dataset
from src.features import build_numeric_preprocess
from src.model import build_model

def load_cfg(path="config/train.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_confusion_matrix(y_true, y_pred, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.colorbar()
    
    # Add text annotations
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
            
    plt.tight_layout()
    plt.ylabel("True")
    plt.xlabel("Pred")
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    # 1. Load Configuration
    cfg = load_cfg()
    
    # 2. Prepare Artifacts Directory
    art_dir = Path(cfg["model"].get("artifacts_dir", "artifacts"))
    art_dir.mkdir(parents=True, exist_ok=True)
    
    # 3. Load Data
    X, y = load_dataset(cfg)
    
    # 4. Split Data
    test_size = cfg["data"]["split"]["test_size"]
    seed = cfg["data"]["split"]["random_state"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    
    # 5. Build Pipeline
    # Preprocessing -> Model
    preprocess_step = build_numeric_preprocess()
    model_step = build_model(cfg)
    
    pipeline = Pipeline([
        ("preprocess", preprocess_step),
        ("model", model_step)
    ])
    
    # 6. Train
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # 7. Evaluate
    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # 8. Save Artifacts (The "M" in MLOps)
    # Save Model
    joblib.dump(pipeline, art_dir / "model.joblib")
    
    # Save Metrics
    metrics = {"accuracy": accuracy, "f1_macro": f1}
    with open(art_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    # Save Plot
    save_confusion_matrix(y_test, y_pred, art_dir / "confusion_matrix.png")
    
    print(f"Artifacts saved to {art_dir}/")

if __name__ == "__main__":
    main()
