"""
Time-to-Failure & Remaining Useful Life (RUL) Regression Module (Bonus Task 1).
Estimates remaining useful tool lifetime (minutes) based on sensor degradation trajectories.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def prepare_rul_dataset(df: pd.DataFrame, max_tool_life=240.0) -> pd.DataFrame:
    """
    Constructs target Remaining Useful Life (RUL) column in minutes.
    RUL is defined as remaining operational lifetime until tool wear reaches failure threshold (max_tool_life).
    """
    df = df.copy()
    
    # Calculate RUL as remaining capacity before maximum safe tool wear limit
    df['RUL'] = np.maximum(0, max_tool_life - df['Tool_Wear'])
    return df

def train_and_evaluate_rul_models(df: pd.DataFrame, save_plots=True):
    """
    Trains regression models to predict Remaining Useful Life (RUL) in minutes.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    df_rul = prepare_rul_dataset(df)
    
    feature_cols = [
        'Type_Enc', 'Air_Temp', 'Process_Temp', 'Rotational_Speed', 
        'Torque', 'Temp_Diff', 'Power_kW', 'Overstrain_Product', 'Temp_Ratio'
    ]
    
    X = df_rul[feature_cols]
    y = df_rul['RUL']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    regressors = {
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
        'XGBoost Regressor': XGBRegressor(n_estimators=100, learning_rate=0.05, n_jobs=-1, random_state=42)
    }
    
    results = {}
    best_model_name = None
    best_r2 = -float('inf')
    best_y_pred = None
    
    for name, model in regressors.items():
        print(f"[RUL Regression] Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'scaler': scaler,
            'y_pred': y_pred,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2
        }
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_y_pred = y_pred
            
    if save_plots:
        # Plot 1: Actual vs Predicted RUL scatter plot for best model
        plt.figure(figsize=(9, 7))
        plt.scatter(y_test, best_y_pred, alpha=0.4, color='#2980b9', edgecolors='k', s=30)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, label='Perfect Prediction (1:1)')
        plt.title(f"RUL Estimation: Actual vs Predicted ({best_model_name})\nMAE: {results[best_model_name]['MAE']:.2f} min | R²: {results[best_model_name]['R2']:.4f}", fontsize=13, fontweight='bold')
        plt.xlabel("Actual Remaining Useful Life (minutes)", fontsize=11)
        plt.ylabel("Predicted Remaining Useful Life (minutes)", fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "rul_actual_vs_predicted.png"), dpi=300)
        plt.close()

        # Plot 2: Residual Analysis Plot
        residuals = y_test - best_y_pred
        plt.figure(figsize=(9, 6))
        sns.histplot(residuals, kde=True, color='#8e44ad', bins=40)
        plt.axvline(0, color='red', linestyle='--', linewidth=1.5)
        plt.title(f"RUL Prediction Error Distribution (Residuals) - {best_model_name}", fontsize=13, fontweight='bold')
        plt.xlabel("Prediction Residual (Actual RUL - Predicted RUL in minutes)", fontsize=11)
        plt.ylabel("Frequency", fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "rul_residuals.png"), dpi=300)
        plt.close()
        
        print(f"[RUL Regression] Saved regression evaluation plots to {OUTPUT_DIR}")
        
    return results, best_model_name

if __name__ == '__main__':
    from data_loader import load_raw_data, preprocess_and_engineer
    df = load_raw_data()
    df_prep = preprocess_and_engineer(df)
    results, best_name = train_and_evaluate_rul_models(df_prep)
    
    print("\n=== Remaining Useful Life (RUL) Regression Results ===")
    for name, res in results.items():
        print(f"Model: {name:<25} | MAE: {res['MAE']:6.2f} min | RMSE: {res['RMSE']:6.2f} min | R²: {res['R2']:7.4f}")
