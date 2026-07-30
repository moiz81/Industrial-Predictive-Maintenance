"""
Classification and FDR Threshold Optimization Module.
Focuses on minimizing False Discovery Rate (FDR = FP / (FP + TP)) to eliminate costly false alarms.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, roc_curve, auc
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def compute_fdr_metrics(y_true, y_prob, threshold=0.5):
    """
    Computes classification metrics given predicted probabilities and decision threshold.
    FDR = FP / (FP + TP) if (FP + TP) > 0 else 0
    Precision = 1 - FDR
    """
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    total_pos_pred = fp + tp
    fdr = (fp / total_pos_pred) if total_pos_pred > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = (tp + tn) / (tp + tn + fp + fn)
    
    return {
        'threshold': threshold,
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'Total_Positives_Predicted': total_pos_pred,
        'FDR': fdr,
        'Precision': precision,
        'Recall': recall,
        'F1_Score': f1,
        'Accuracy': acc
    }

def train_and_evaluate_models(X_train, X_test, y_train, y_test, save_plots=True):
    """
    Trains multiple classification models, performs probability scaling & threshold sweeps,
    and identifies optimal thresholds to minimize False Discovery Rate (FDR).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Standardize numerical features using training set parameters
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Handle imbalance in training set
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=42)
    }
    
    model_results = {}
    thresholds = np.linspace(0.05, 0.95, 91)
    
    for name, model in models.items():
        print(f"[Classifier] Training {name}...")
        model.fit(X_train_scaled, y_train)
        
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
        
        # Threshold sweep
        sweep_metrics = []
        for th in thresholds:
            m = compute_fdr_metrics(y_test, y_prob, threshold=th)
            sweep_metrics.append(m)
            
        sweep_df = pd.DataFrame(sweep_metrics)
        
        # Find threshold at default (0.50) and low-FDR target (e.g. FDR <= 10% or min FDR with TP >= 5)
        default_metrics = compute_fdr_metrics(y_test, y_prob, threshold=0.50)
        
        # Target threshold: highest threshold where FDR is minimized while retaining detection (TP > 0)
        valid_low_fdr = sweep_df[sweep_df['TP'] > 0].sort_values(by=['FDR', 'F1_Score'], ascending=[True, False])
        if len(valid_low_fdr) > 0:
            opt_metrics = valid_low_fdr.iloc[0].to_dict()
        else:
            opt_metrics = default_metrics
            
        model_results[name] = {
            'model': model,
            'scaler': scaler,
            'y_prob': y_prob,
            'roc_auc': roc_auc,
            'sweep_df': sweep_df,
            'default_metrics': default_metrics,
            'optimal_metrics': opt_metrics
        }
    
    if save_plots:
        # Plot 1: FDR vs Threshold curves
        plt.figure(figsize=(12, 7))
        for name, res in model_results.items():
            sweep_df = res['sweep_df']
            plt.plot(sweep_df['threshold'], sweep_df['FDR'] * 100, label=f"{name} (FDR %)", linewidth=2)
        plt.axhline(10, color='red', linestyle='--', label='Target FDR Boundary (10%)')
        plt.axhline(5, color='darkred', linestyle=':', label='Strict FDR Target (5%)')
        plt.title("False Discovery Rate (FDR %) vs Decision Threshold", fontsize=14, fontweight='bold')
        plt.xlabel("Classification Decision Threshold", fontsize=12)
        plt.ylabel("False Discovery Rate (%) [Lower is Better]", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "fdr_vs_threshold.png"), dpi=300)
        plt.close()
        
        # Plot 2: Precision-Recall Curves
        plt.figure(figsize=(10, 7))
        for name, res in model_results.items():
            precision, recall, _ = precision_recall_curve(y_test, res['y_prob'])
            pr_auc = auc(recall, precision)
            plt.plot(recall, precision, label=f"{name} (PR-AUC = {pr_auc:.3f})", linewidth=2)
        plt.title("Precision-Recall Curves (Focus on Low FDR / High Precision)", fontsize=14, fontweight='bold')
        plt.xlabel("Recall (True Positive Rate)", fontsize=12)
        plt.ylabel("Precision (1 - FDR)", fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "precision_recall_curves.png"), dpi=300)
        plt.close()

        # Plot 3: Side-by-side Confusion Matrices at Optimal FDR Thresholds
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        for idx, (name, res) in enumerate(model_results.items()):
            ax = axes[idx]
            opt = res['optimal_metrics']
            th = opt['threshold']
            cm = np.array([[opt['TN'], opt['FP']], [opt['FN'], opt['TP']]], dtype=int)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
            ax.set_title(f"{name} (Th={th:.2f})\nFDR={opt['FDR']*100:.1f}%, Precision={opt['Precision']*100:.1f}%", fontsize=11, fontweight='bold')
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticklabels(['Normal', 'Failure'])
            ax.set_yticklabels(['Normal', 'Failure'])
        plt.suptitle("Confusion Matrices at Minimum FDR Operating Points", fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices_fdr.png"), dpi=300)
        plt.close()

    return model_results

def train_multi_failure_classifiers(df: pd.DataFrame):
    """
    Trains classifiers to predict specific failure modes: TWF, HDF, PWF, OSF.
    """
    from sklearn.model_selection import train_test_split
    failure_types = ['TWF', 'HDF', 'PWF', 'OSF']
    feature_cols = [
        'Type_Enc', 'Air_Temp', 'Process_Temp', 'Rotational_Speed', 
        'Torque', 'Tool_Wear', 'Temp_Diff', 'Power_kW', 
        'Overstrain_Product', 'Temp_Ratio'
    ]
    
    multi_results = {}
    for f_type in failure_types:
        y = df[f_type]
        if y.sum() < 5:
            continue
        X_train, X_test, y_train, y_test = train_test_split(df[feature_cols], y, test_size=0.2, random_state=42, stratify=y)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        clf = XGBClassifier(n_estimators=100, eval_metric='logloss', random_state=42)
        clf.fit(X_train_scaled, y_train)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]
        auc_score = roc_auc_score(y_test, y_prob)
        
        metrics = compute_fdr_metrics(y_test, y_prob, threshold=0.5)
        multi_results[f_type] = {
            'model': clf,
            'roc_auc': auc_score,
            'metrics': metrics
        }
    return multi_results

if __name__ == '__main__':
    from data_loader import load_raw_data, preprocess_and_engineer, get_train_test_splits
    df = load_raw_data()
    df_prep = preprocess_and_engineer(df)
    X_tr, X_te, y_tr, y_te, feats = get_train_test_splits(df_prep)
    
    results = train_and_evaluate_models(X_tr, X_te, y_tr, y_te)
    
    print("\n=== Model Comparison at Default vs Minimum FDR Thresholds ===")
    for name, res in results.items():
        def_m = res['default_metrics']
        opt_m = res['optimal_metrics']
        print(f"\nModel: {name} (ROC-AUC: {res['roc_auc']:.4f})")
        print(f"  [Default Th 0.50] FDR: {def_m['FDR']*100:5.2f}% | Precision: {def_m['Precision']*100:5.2f}% | Recall: {def_m['Recall']*100:5.2f}% | FP: {def_m['FP']} | TP: {def_m['TP']}")
        print(f"  [Tuned Th {opt_m['threshold']:.2f}] FDR: {opt_m['FDR']*100:5.2f}% | Precision: {opt_m['Precision']*100:5.2f}% | Recall: {opt_m['Recall']*100:5.2f}% | FP: {opt_m['FP']} | TP: {opt_m['TP']}")
