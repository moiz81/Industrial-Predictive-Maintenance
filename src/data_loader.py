"""
Data Loader Module for AI4I 2020 Predictive Maintenance Dataset.
Handles automated fetching, cleaning, feature preparation, and train-test splitting.
"""

import os
import urllib.request
import zipfile
import io
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

DATASET_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSV_PATH = os.path.join(DATA_DIR, "ai4i2020.csv")

def load_raw_data(force_download=False) -> pd.DataFrame:
    """
    Downloads and loads the AI4I 2020 Predictive Maintenance Dataset.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    
    if force_download or not os.path.exists(CSV_PATH):
        print(f"[DataLoader] Downloading dataset from {DATASET_URL}...")
        req = urllib.request.urlopen(DATASET_URL)
        with zipfile.ZipFile(io.BytesIO(req.read())) as z:
            z.extract("ai4i2020.csv", path=DATA_DIR)
        print(f"[DataLoader] Saved dataset to {CSV_PATH}")
    else:
        print(f"[DataLoader] Loading cached dataset from {CSV_PATH}")
        
    df = pd.read_csv(CSV_PATH)
    
    # Rename columns for convenience and cleanliness
    col_mapping = {
        'UDI': 'UDI',
        'Product ID': 'Product_ID',
        'Type': 'Type',
        'Air temperature [K]': 'Air_Temp',
        'Process temperature [K]': 'Process_Temp',
        'Rotational speed [rpm]': 'Rotational_Speed',
        'Torque [Nm]': 'Torque',
        'Tool wear [min]': 'Tool_Wear',
        'Machine failure': 'Machine_Failure',
        'TWF': 'TWF',
        'HDF': 'HDF',
        'PWF': 'PWF',
        'OSF': 'OSF',
        'RNF': 'RNF'
    }
    df.rename(columns=col_mapping, inplace=True)
    return df

def preprocess_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocesses raw DataFrame and adds domain-specific engineered features:
    - Temp_Diff: Process_Temp - Air_Temp (Critical for Heat Dissipation Failure HDF)
    - Power_kW: Rotational_Speed * Torque * (2 * pi / 60) / 1000 (Critical for Power Failure PWF)
    - Overstrain_Product: Tool_Wear * Torque (Critical for Overstrain Failure OSF)
    - Temp_Ratio: Process_Temp / Air_Temp
    - Type_Enc: Ordinal encoding for Type (L=0, M=1, H=2)
    """
    df = df.copy()
    
    # Map Type: L (Low 50%), M (Medium 30%), H (High 20%)
    type_map = {'L': 0, 'M': 1, 'H': 2}
    df['Type_Enc'] = df['Type'].map(type_map)
    
    # Domain-specific Feature Engineering
    df['Temp_Diff'] = df['Process_Temp'] - df['Air_Temp']
    # Power in kW = Torque (Nm) * Speed (rpm) * (2*pi/60) / 1000
    df['Power_kW'] = df['Torque'] * df['Rotational_Speed'] * (2 * np.pi / 60) / 1000.0
    df['Overstrain_Product'] = df['Tool_Wear'] * df['Torque']
    df['Temp_Ratio'] = df['Process_Temp'] / df['Air_Temp']
    
    return df

def get_train_test_splits(df: pd.DataFrame, test_size=0.2, random_state=42):
    """
    Splits dataset into stratified train and test sets prior to scaling.
    Returns: X_train, X_test, y_train, y_test, df_train, df_test
    """
    feature_cols = [
        'Type_Enc', 'Air_Temp', 'Process_Temp', 'Rotational_Speed', 
        'Torque', 'Tool_Wear', 'Temp_Diff', 'Power_kW', 
        'Overstrain_Product', 'Temp_Ratio'
    ]
    target_col = 'Machine_Failure'
    
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, feature_cols

if __name__ == '__main__':
    df = load_raw_data()
    df_prep = preprocess_and_engineer(df)
    X_tr, X_te, y_tr, y_te, feats = get_train_test_splits(df_prep)
    print(f"Dataset Loaded. Total Rows: {len(df)}")
    print(f"Failures: {df['Machine_Failure'].sum()} ({df['Machine_Failure'].mean()*100:.2f}%)")
    print(f"Features ({len(feats)}): {feats}")
