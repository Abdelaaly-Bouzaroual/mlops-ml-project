import json
from pathlib import Path
import joblib
import yaml
from sklearn.metrics import classification_report
from src.data import load_dataset

def load_cfg(path="config/train.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main():
    # 1. Load Config
    cfg = load_cfg()
    
    # 2. Locate Artifacts (Fixing path to match train.yaml structure)
    # The YAML puts artifacts_dir under 'model'
    art_dir = Path(cfg["model"].get("artifacts_dir", "artifacts"))
    
    # 3. Load Model
    print(f"Loading model from {art_dir / 'model.joblib'}...")
    model = joblib.load(art_dir / "model.joblib")
    
    # 4. Load Data (Baseline: Iris)
    X, y = load_dataset(cfg)
    
    # 5. Predict & Generate Report
    print("Generating classification report...")
    pred = model.predict(X)
    
    report = classification_report(y, pred, output_dict=True)
    
    # 6. Save Report
    out_path = art_dir / "report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
        
    print(f"Evaluate OK: Saved to {out_path}")

if __name__ == "__main__":
    main()
