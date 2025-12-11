"""
train_model.py

Script to prepare dataset, train a classification model to predict laptop category
(Gaming, Editing, Office, Pelajar) and save the trained model to `model.pkl`.

Usage:
    python train_model.py --input laptops.csv
If `laptops.csv` is not provided, the script will use a synthetic dataset file
`sample_synthetic_laptops.csv` included in this package.

Output:
    - model.pkl  (saved sklearn pipeline)
    - label_map.json (mapping label->index)
"""
import argparse
import os
import json
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

def generate_label_from_typename(typename):
    # basic mapping: if "Gaming" in type -> Gaming
    t = str(typename).lower()
    if "gaming" in t or "gamer" in t:
        return "Gaming"
    if "workstation" in t or "work" in t:
        return "Editing"
    # ultrabook / notebook -> Office; use price to separate Pelajar
    if "ultrabook" in t or "notebook" in t or "laptop" in t:
        return "Office"
    return "Office"

def load_or_generate(input_file):
    if input_file and os.path.exists(input_file):
        print(f"Loading dataset from {input_file}")
        df = pd.read_csv(input_file)
    else:
        print("Using provided synthetic dataset (sample_synthetic_laptops.csv).")
        df = pd.read_csv("sample_synthetic_laptops.csv")
    return df

def preprocess_and_label(df):
    # We'll create a target column 'category' from TypeName if present or from heuristics
    if "TypeName" in df.columns:
        df["category"] = df["TypeName"].apply(generate_label_from_typename)
    elif "Kebutuhan" in df.columns:
        df["category"] = df["Kebutuhan"]
    else:
        # fallback: use Price_euros threshold to map to categories
        df["category"] = df["Price_euros"].apply(lambda p: "Pelajar" if p<500 else ("Office" if p<1000 else ("Editing" if p<1500 else "Gaming")))
    # standardize column names used in the app
    # keep columns: Company, Inches, CPU, RAM, GPU, Memory, Price_euros
    # Ensure RAM numeric
    if "RAM" in df.columns:
        def parse_ram(x):
            try:
                return int(str(x).lower().replace("gb","").strip())
            except:
                return np.nan
        df["RAM_GB"] = df["RAM"].apply(parse_ram)
    else:
        df["RAM_GB"] = df.get("RAM_GB", np.nan)

    if "Price_euros" not in df.columns and "Price (Euro)" in df.columns:
        df["Price_euros"] = df["Price (Euro)"]
    if "Price_euros" not in df.columns:
        df["Price_euros"] = df.get("Price", np.nan)

    # Keep relevant cols
    features = ["Company","Inches","CPU","RAM_GB","GPU","Memory","Price_euros","category"]
    for c in features:
        if c not in df.columns:
            df[c] = np.nan
    df = df[features].copy()
    df = df.dropna(subset=["RAM_GB","Price_euros"])
    return df

def train(df, output_model_path="model.pkl", label_map_path="label_map.json"):
    X = df[["Company","Inches","CPU","RAM_GB","GPU","Memory","Price_euros"]]
    y = df["category"]

    # split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

    # Preprocessing: categorical and numeric
    categorical_cols = ["Company","CPU","GPU","Memory"]
    numeric_cols = ["Inches","RAM_GB","Price_euros"]

    cat_pipe = OneHotEncoder(handle_unknown="ignore")
    num_pipe = StandardScaler()

    preproc = ColumnTransformer(transformers=[
        ("cat", cat_pipe, categorical_cols),
        ("num", num_pipe, numeric_cols)
    ], remainder="drop")

    clf = RandomForestClassifier(n_estimators=150, random_state=42)

    pipe = Pipeline(steps=[("preproc", preproc), ("clf", clf)])

    pipe.fit(X_train, y_train)
    acc = pipe.score(X_test, y_test)
    print(f"Validation accuracy: {acc:.4f}")

    joblib.dump(pipe, output_model_path)
    print(f"Saved model to {output_model_path}")

    # save label map
    labels = sorted(list(set(y)))
    label_map = {label: i for i,label in enumerate(labels)}
    with open(label_map_path,"w") as f:
        json.dump(label_map,f)
    print(f"Saved label map to {label_map_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", help="Path to laptops CSV (optional)", default=None)
    parser.add_argument("--out", help="Model output path", default="model.pkl")
    args = parser.parse_args()

    df = load_or_generate(args.input)
    df = preprocess_and_label(df)
    train(df, args.out)
