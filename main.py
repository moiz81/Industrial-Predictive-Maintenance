"""
Main Orchestrator Script for Industrial Predictive Maintenance Pipeline.
Runs End-to-End Data Ingestion, EDA, Lead Indicator Analysis, Low-FDR Classification, and RUL Regression.
"""

import os
import sys
import pandas as pd
import numpy as np

# Ensure src is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from data_loader import load_raw_data, preprocess_and_engineer, get_train_test_splits
from eda_correlation import perform_correlation_analysis
from classifier_fdr import train_and_evaluate_models, train_multi_failure_classifiers
from rul_regression import train_and_evaluate_rul_models

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

def run_pipeline():
    print("=" * 80)
    print(" INDUSTRIAL PREDICTIVE MAINTENANCE PIPELINE (AI4I 2020 DATASET)")
    print("=" * 80)
    
    # 1. Data Ingestion & Engineering
    print("\n[STEP 1] Data Ingestion and Feature Engineering...")
    df_raw = load_raw_data()
    df_prep = preprocess_and_engineer(df_raw)
    X_train, X_test, y_train, y_test, feature_cols = get_train_test_splits(df_prep)
    
    print(f"-> Total Dataset Rows: {len(df_prep)}")
    print(f"-> Training Set: {len(X_train)} | Test Set: {len(X_test)}")
    print(f"-> Failure Rate: {df_prep['Machine_Failure'].sum()} failures ({df_prep['Machine_Failure'].mean()*100:.2f}%)")
    
    # 2. EDA & Lead Indicator Correlation Analysis (Bonus 2)
    print("\n[STEP 2] Correlation Analysis & Lead Indicator Identification (Bonus 2)...")
    corr_res = perform_correlation_analysis(df_prep, save_plots=True)
    lead_ind = corr_res['lead_indicators']
    
    print("\n  Summary of Lead Sensor Indicators per Failure Mode:")
    print("  " + "-" * 65)
    print(f"  {'Failure Mode':<25} | {'Lead Sensor Indicator':<25} | {'Correlation (r)':<12}")
    print("  " + "-" * 65)
    for f_mode, info in lead_ind.items():
        print(f"  {f_mode:<25} | {info['sensor']:<25} | {info['correlation']:^+12.4f}")
    print("  " + "-" * 65)

    # 3. Machine Failure Classification & FDR Threshold Optimization (Core Task)
    print("\n[STEP 3] Model Training & False Discovery Rate (FDR) Threshold Optimization...")
    clf_results = train_and_evaluate_models(X_train, X_test, y_train, y_test, save_plots=True)
    
    print("\n  Classification Results Summary (Default 0.50 Threshold vs Min-FDR Threshold):")
    print("  " + "=" * 90)
    print(f"  {'Model':<20} | {'Mode':<10} | {'Thresh':<6} | {'FDR (%)':<8} | {'Prec (%)':<8} | {'Rec (%)':<8} | {'F1':<6} | {'FP':<4} | {'TP':<4}")
    print("  " + "=" * 90)
    
    for name, res in clf_results.items():
        def_m = res['default_metrics']
        opt_m = res['optimal_metrics']
        print(f"  {name:<20} | {'Default':<10} | {def_m['threshold']:<6.2f} | {def_m['FDR']*100:<8.2f} | {def_m['Precision']*100:<8.2f} | {def_m['Recall']*100:<8.2f} | {def_m['F1_Score']:<6.3f} | {def_m['FP']:<4} | {def_m['TP']:<4}")
        print(f"  {'':<20} | {'Opt FDR':<10} | {opt_m['threshold']:<6.2f} | {opt_m['FDR']*100:<8.2f} | {opt_m['Precision']*100:<8.2f} | {opt_m['Recall']*100:<8.2f} | {opt_m['F1_Score']:<6.3f} | {opt_m['FP']:<4} | {opt_m['TP']:<4}")
        print("  " + "-" * 90)

    # 4. Multi-Label Failure Type Classification
    print("\n[STEP 4] Multi-Label Specific Failure Mode Classification...")
    multi_clf = train_multi_failure_classifiers(df_prep)
    for f_type, res in multi_clf.items():
        m = res['metrics']
        print(f"  Failure Mode: {f_type:<5} | ROC-AUC: {res['roc_auc']:.4f} | Precision: {m['Precision']*100:.1f}% | Recall: {m['Recall']*100:.1f}%")

    # 5. Time-to-Failure / Remaining Useful Life (RUL) Regression Model (Bonus 1)
    print("\n[STEP 5] Time-to-Failure / Remaining Useful Life (RUL) Regression (Bonus 1)...")
    rul_results, best_rul_name = train_and_evaluate_rul_models(df_prep, save_plots=True)
    
    print("\n  Remaining Useful Life (RUL) Model Evaluation:")
    print("  " + "-" * 60)
    print(f"  {'Regression Model':<25} | {'MAE (min)':<10} | {'RMSE (min)':<10} | {'R² Score':<10}")
    print("  " + "-" * 60)
    for name, res in rul_results.items():
        marker = " *" if name == best_rul_name else ""
        print(f"  {name:<25} | {res['MAE']:<10.2f} | {res['RMSE']:<10.2f} | {res['R2']:<10.4f}{marker}")
    print("  " + "-" * 60)

    print(f"\n[SUCCESS] Pipeline Execution Complete! All plots and artifacts saved to: {OUTPUT_DIR}")
    print("=" * 80)

if __name__ == '__main__':
    run_pipeline()
