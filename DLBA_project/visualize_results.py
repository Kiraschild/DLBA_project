"""
Visualize and compare experiment results.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import glob
from config import get_config


def load_results(results_dir):
    """Load all result JSON files"""
    results = []
    json_files = glob.glob(os.path.join(results_dir, "*_results.json"))
    
    for json_file in json_files:
        with open(json_file, 'r') as f:
            result = json.load(f)
            # Extract experiment name from filename
            exp_name = os.path.basename(json_file).replace('_results.json', '')
            result['experiment'] = exp_name
            results.append(result)
    
    return pd.DataFrame(results)


def create_comparison_plots(df, save_dir):
    """Create comparison plots for different metrics"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)
    
    # Parse experiment names to extract components
    df['model'] = df['experiment'].str.split('_').str[0]
    df['dataset'] = df['experiment'].str.split('_').str[1]
    df['pruning_method'] = df['experiment'].str.split('_').str[2]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Accuracy comparison
    if 'accuracy' in df.columns:
        sns.barplot(data=df, x='pruning_method', y='accuracy', hue='model', ax=axes[0, 0])
        axes[0, 0].set_title('Accuracy by Pruning Method')
        axes[0, 0].set_ylabel('Accuracy (%)')
        axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. ECE comparison
    if 'ece' in df.columns:
        sns.barplot(data=df, x='pruning_method', y='ece', hue='model', ax=axes[0, 1])
        axes[0, 1].set_title('Expected Calibration Error (ECE) by Pruning Method')
        axes[0, 1].set_ylabel('ECE (lower is better)')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 3. OOD Detection (AUROC)
    if 'auroc' in df.columns:
        df_auroc = df[df['auroc'].notna()]
        if len(df_auroc) > 0:
            sns.barplot(data=df_auroc, x='pruning_method', y='auroc', hue='model', ax=axes[1, 0])
            axes[1, 0].set_title('OOD Detection AUROC by Pruning Method')
            axes[1, 0].set_ylabel('AUROC (higher is better)')
            axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 4. Robustness (PGD accuracy)
    if 'pgd_accuracy' in df.columns:
        df['pgd_accuracy_pct'] = df['pgd_accuracy'] * 100
        sns.barplot(data=df, x='pruning_method', y='pgd_accuracy_pct', hue='model', ax=axes[1, 1])
        axes[1, 1].set_title('PGD Robustness by Pruning Method')
        axes[1, 1].set_ylabel('PGD Accuracy (%)')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'comparison_plots.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Comparison plots saved to {plot_path}")
    plt.close()


def create_summary_table(df, save_dir):
    """Create a formatted summary table"""
    # Select key columns
    key_cols = ['experiment', 'accuracy', 'ece', 'auroc', 'fgsm_accuracy', 'pgd_accuracy']
    available_cols = [col for col in key_cols if col in df.columns]
    summary_df = df[available_cols].copy()
    
    # Format percentages
    for col in ['accuracy', 'fgsm_accuracy', 'pgd_accuracy']:
        if col in summary_df.columns:
            if col == 'accuracy':
                # Already in percentage
                summary_df[col] = summary_df[col].round(2)
            else:
                summary_df[col] = (summary_df[col] * 100).round(2)
    
    # Format other metrics
    if 'ece' in summary_df.columns:
        summary_df['ece'] = summary_df['ece'].round(4)
    if 'auroc' in summary_df.columns:
        summary_df['auroc'] = summary_df['auroc'].round(4)
    
    # Save
    table_path = os.path.join(save_dir, 'summary_table.csv')
    summary_df.to_csv(table_path, index=False)
    print(f"\nSummary table saved to {table_path}")
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    print(summary_df.to_string(index=False))
    
    return summary_df


def main():
    """Main function to visualize results"""
    config = get_config()
    results_dir = config.save_dir
    
    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} does not exist.")
        print("Please run experiments first using train.py and evaluate.py")
        return
    
    print("Loading results...")
    df = load_results(results_dir)
    
    if len(df) == 0:
        print("No results found. Please run experiments first.")
        return
    
    print(f"Loaded {len(df)} experiment results")
    
    # Create visualizations
    print("\nCreating visualizations...")
    create_comparison_plots(df, results_dir)
    
    # Create summary table
    print("\nCreating summary table...")
    create_summary_table(df, results_dir)


if __name__ == '__main__':
    main()

