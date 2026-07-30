"""
EDA and Lead Indicator Correlation Analysis Module (Bonus Task 2).
Performs correlation analysis to identify leading sensor indicators for machine failure modes.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")

def perform_correlation_analysis(df: pd.DataFrame, save_plots=True) -> dict:
    """
    Computes Pearson and Spearman correlations between sensors/engineered features
    and specific machine failure modes.
    
    Failure Modes:
    - TWF: Tool Wear Failure
    - HDF: Heat Dissipation Failure
    - PWF: Power Failure
    - OSF: Overstrain Failure
    - RNF: Random Failure
    - Machine_Failure: Overall failure indicator
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    sensor_cols = [
        'Air_Temp', 'Process_Temp', 'Rotational_Speed', 'Torque', 'Tool_Wear',
        'Temp_Diff', 'Power_kW', 'Overstrain_Product', 'Temp_Ratio'
    ]
    failure_cols = ['Machine_Failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    
    analysis_df = df[sensor_cols + failure_cols].copy()
    
    corr_matrix = analysis_df.corr(method='pearson')
    
    # Calculate correlations between sensors and each failure mode
    failure_corr = corr_matrix.loc[sensor_cols, failure_cols]
    
    # Find lead indicator for each failure mode
    lead_indicators = {}
    for f_col in failure_cols:
        # Sort by absolute correlation magnitude
        sorted_corr = failure_corr[f_col].abs().sort_values(ascending=False)
        top_sensor = sorted_corr.index[0]
        actual_val = failure_corr.loc[top_sensor, f_col]
        lead_indicators[f_col] = {
            'sensor': top_sensor,
            'correlation': actual_val,
            'all_correlations': failure_corr[f_col].to_dict()
        }
    
    if save_plots:
        # Plot 1: Full Correlation Matrix Heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5)
        plt.title("Industrial Predictive Maintenance - Sensor & Failure Correlation Heatmap", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plot1_path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
        plt.savefig(plot1_path, dpi=300)
        plt.close()
        
        # Plot 2: Failure Mode Lead Indicators Bar Plot
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        
        failure_titles = {
            'Machine_Failure': 'Overall Machine Failure',
            'TWF': 'Tool Wear Failure (TWF)',
            'HDF': 'Heat Dissipation Failure (HDF)',
            'PWF': 'Power Failure (PWF)',
            'OSF': 'Overstrain Failure (OSF)',
            'RNF': 'Random Failure (RNF)'
        }
        
        for idx, f_col in enumerate(failure_cols):
            ax = axes[idx]
            corrs = failure_corr[f_col].sort_values(ascending=True)
            colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in corrs.values]
            bars = ax.barh(corrs.index, corrs.values, color=colors)
            ax.set_title(failure_titles[f_col], fontsize=11, fontweight='bold')
            ax.set_xlabel("Pearson Correlation")
            ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
            
            # Annotate lead indicator
            top_sensor = lead_indicators[f_col]['sensor']
            top_val = lead_indicators[f_col]['correlation']
            ax.text(0.05, 0.05, f"Lead Indicator: {top_sensor}\n(r = {top_val:.3f})", 
                    transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.5))
        
        plt.suptitle("Lead Sensor Indicators across Machine Failure Modes", fontsize=15, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plot2_path = os.path.join(OUTPUT_DIR, "lead_indicators.png")
        plt.savefig(plot2_path, dpi=300)
        plt.close()
        
        print(f"[EDA] Generated and saved correlation plots to {OUTPUT_DIR}")
        
    return {
        'correlation_matrix': corr_matrix,
        'failure_correlations': failure_corr,
        'lead_indicators': lead_indicators
    }

if __name__ == '__main__':
    from data_loader import load_raw_data, preprocess_and_engineer
    df = load_raw_data()
    df_prep = preprocess_and_engineer(df)
    results = perform_correlation_analysis(df_prep)
    print("\n=== Lead Sensor Indicators ===")
    for f_mode, info in results['lead_indicators'].items():
        print(f"Failure Mode: {f_mode:<15} | Lead Indicator: {info['sensor']:<20} | r = {info['correlation']:+.4f}")
