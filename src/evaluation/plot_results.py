import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_evaluation_results(csv_path="data/results/comprehensive_eval/accuracy_report.csv", 
                            output_dir="data/results/comprehensive_eval"):
    """Reads the evaluation CSV, fixes tie logic, saves corrected CSV and plots comparisons."""
    
    # 1. Load Data
    print(f"Loading results from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 2. Fix Tie Logic (In earlier runs, Exact Ties were marked as 'Baseline')
    # Let's recalculate the 'Winner' correctly.
    def get_winner(row):
        # We consider a tie if the total sum of metrics is extremely close
        base_score = row['Base_Dino'] + row['Base_SSIM']
        prog_score = row['Prog_Dino'] + row['Prog_SSIM']
        
        if abs(base_score - prog_score) < 1e-4:
            return "Tie"
        elif prog_score > base_score:
            return "Progressive (Ours)"
        else:
            return "Baseline"
            
    df['Winner'] = df.apply(get_winner, axis=1)
    
    # Save the corrected CSV
    corrected_csv_path = os.path.join(output_dir, "accuracy_report_corrected.csv")
    df.to_csv(corrected_csv_path, index=False)
    print(f"Saved corrected CSV to: {corrected_csv_path}")
    
    # 3. Calculate Averages (exclude completely failed generations where all scores are 0.0 to prevent skew)
    valid_df = df[(df['Base_Dino'] > 0) | (df['Prog_Dino'] > 0)]
    
    avg_base_dino = valid_df['Base_Dino'].mean()
    avg_prog_dino = valid_df['Prog_Dino'].mean()
    
    avg_base_ssim = valid_df['Base_SSIM'].mean()
    avg_prog_ssim = valid_df['Prog_SSIM'].mean()
    
    # 4. Create the Plot
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Model Comparison: Baseline vs. Progressive Generation', fontsize=18, fontweight='bold', y=1.05)
    
    # Colors
    color_base = '#3498db'  # Blue
    color_prog = '#2ecc71'  # Green
    color_tie = '#95a5a6'   # Gray
    
    # --- Subplot 1: Average Metrics Comparison ---
    metrics = ['DinoScore (Higher=Better)', 'SSIM (Higher=Better)']
    base_scores = [avg_base_dino, avg_base_ssim]
    prog_scores = [avg_prog_dino, avg_prog_ssim]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    rects1 = ax1.bar(x - width/2, base_scores, width, label='Baseline (StarVector)', color=color_base, edgecolor='black', linewidth=1)
    rects2 = ax1.bar(x + width/2, prog_scores, width, label='Progressive (Ours)', color=color_prog, edgecolor='black', linewidth=1)
    
    ax1.set_ylabel('Average Score', fontsize=12)
    ax1.set_title('Average Performance across Valid Samples', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=12)
    ax1.set_ylim(0, 1.1)
    ax1.legend(fontsize=12)
    
    # Add value labels
    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax1.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

    # --- Subplot 2: Win Rate Distribution ---
    winner_counts = df['Winner'].value_counts()
    # Ensure all categories exist even if 0
    for cat in ['Baseline', 'Progressive (Ours)', 'Tie']:
        if cat not in winner_counts:
            winner_counts[cat] = 0
            
    # Sort for consistent pie chart colors
    plot_labels = ['Baseline', 'Progressive (Ours)', 'Tie']
    plot_sizes = [winner_counts['Baseline'], winner_counts['Progressive (Ours)'], winner_counts['Tie']]
    plot_colors = [color_base, color_prog, color_tie]
    
    # Filter out 0% wedges
    filtered_labels = [l for l, s in zip(plot_labels, plot_sizes) if s > 0]
    filtered_sizes = [s for s in plot_sizes if s > 0]
    filtered_colors = [c for c, s in zip(plot_colors, plot_sizes) if s > 0]

    wedges, texts, autotexts = ax2.pie(filtered_sizes, labels=filtered_labels, colors=filtered_colors, 
                                      autopct='%1.1f%%', startangle=90, 
                                      wedgeprops={'edgecolor': 'black', 'linewidth': 1})
    
    plt.setp(autotexts, size=12, weight="bold", color="white")
    plt.setp(texts, size=12)
    ax2.set_title(f'Win Rate Distribution (Total Samples: {len(df)})', fontsize=14)
    
    # 5. Save the Plot
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "model_comparison_plot.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved comparison plot to: {plot_path}")
    
    return plot_path, corrected_csv_path

if __name__ == "__main__":
    # Execute the plotting script
    import sys
    # Use absolute paths if run from root
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    csv_file = os.path.join(root_dir, "data", "results", "comprehensive_eval", "accuracy_report.csv")
    out_dir = os.path.join(root_dir, "data", "results", "comprehensive_eval")
    
    plot_evaluation_results(csv_file, out_dir)
