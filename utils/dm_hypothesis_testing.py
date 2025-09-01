
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import shapiro, skew, kurtosis, wilcoxon, ttest_rel, rankdata
from scipy import stats
import shutil
import os

# ====== Hypothesis testing: Statistical analysis

# ==== 1. Compute metrics
def compute_thresholded_rse(df, recall_col="RC2WN", size_col="CS_2_clusters", threshold=0.95):
    """Normalize recall and RSE, then threshold RSE if recall < threshold."""
    df = df.copy()
    df["Recall"] = df[recall_col] / 100.0
    df["RSE"] = (100.0 - df[size_col]) / 100.0
    df["RSE_thresholded"] = df["RSE"].where(df["Recall"] >= threshold, 0.0)
    return df


# ==== 2. Normality check helper
def check_normality(data, variable_name="Variable", plot=True):
    """Run normality diagnostics on a 1D numeric array or Series."""
    data = np.asarray(data).flatten()
    summary = {}

    # Shapiro–Wilk test
    stat, p = shapiro(data)
    summary["Shapiro-Wilk p-value"] = p
    summary["Normal?"] = p > 0.05

    # Skew & Kurtosis
    summary["Skewness"] = skew(data)
    summary["Kurtosis"] = kurtosis(data)

    if plot:
        plt.figure(figsize=(14, 4))

        plt.subplot(1, 2, 1)
        sns.histplot(data, kde=True, color="skyblue")
        plt.title(f"{variable_name} Histogram + KDE")

        plt.subplot(1, 2, 2)
        stats.probplot(data, dist="norm", plot=plt)
        plt.title(f"{variable_name} Q–Q Plot")

        plt.tight_layout()
        plt.show()

    return summary


# ==== 3. Main comparison pipeline
def compare_experiments_with_normality(
        csv_a, csv_b, label_a, label_b,
        recall_threshold=0.95, target_measures=None, plot=True
):
    """Compare experiments with automatic normality check and correct test selection."""
    # Load CSVs
    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)

    # Optional filter
    if target_measures:
        df_a = df_a[df_a["Measures"].astype(str).isin([str(m) for m in target_measures])]
        df_b = df_b[df_b["Measures"].astype(str).isin([str(m) for m in target_measures])]

    # Compute metrics
    df_a = compute_thresholded_rse(df_a, "RC2WN", "CS_2_clusters", threshold=recall_threshold)
    df_b = compute_thresholded_rse(df_b, "RC2WN", "CS_2_clusters", threshold=recall_threshold)

    # Rename
    df_a = df_a[["Dataset", "Measures", "Recall", "RSE", "RSE_thresholded"]].rename(columns={
        "Recall": f"Recall_{label_a}",
        "RSE": f"RSE_{label_a}",
        "RSE_thresholded": f"RSE_{label_a}_filtered"
    })
    df_b = df_b[["Dataset", "Measures", "Recall", "RSE", "RSE_thresholded"]].rename(columns={
        "Recall": f"Recall_{label_b}",
        "RSE": f"RSE_{label_b}",
        "RSE_thresholded": f"RSE_{label_b}_filtered"
    })

    # Merge
    merged_df = pd.merge(df_a, df_b, on=["Dataset", "Measures"])

    # === Extract paired data for each metric
    metrics_to_compare = [
        ("Recall", f"Recall_{label_a}", f"Recall_{label_b}"),
        ("RSE_thresholded", f"RSE_{label_a}_filtered", f"RSE_{label_b}_filtered")
    ]

    stats_results = {"Recall_Threshold": recall_threshold}

    for metric_name, col_a, col_b in metrics_to_compare:
        data_a = merged_df[col_a]
        data_b = merged_df[col_b]
        diff = data_b - data_a

        # Normality check on differences
        normality = check_normality(diff, variable_name=f"{metric_name} Difference", plot=plot)
        stats_results[f"{metric_name}_Normality"] = normality

        # Decide test
        if normality["Normal?"]:
            stat, pval = ttest_rel(data_a, data_b)
            test_name = "Paired t-test"
            # Cohen's d for paired samples
            d = (diff.mean()) / diff.std(ddof=1)
            effect_size = d
        else:
            stat, pval = wilcoxon(data_a, data_b)
            test_name = "Wilcoxon"
            # Effect size r
            z = stats.norm.ppf(pval / 2) if pval > 0 else 0
            effect_size = abs(z / np.sqrt(len(diff)))

        stats_results[f"{metric_name}_Test"] = test_name
        stats_results[f"{metric_name}_p"] = pval
        stats_results[f"{metric_name}_EffectSize"] = effect_size

    # Optional plot
    if plot:
        melted = pd.melt(
            merged_df,
            id_vars=["Dataset", "Measures"],
            value_vars=[f"Recall_{label_a}", f"Recall_{label_b}",
                        f"RSE_{label_a}_filtered", f"RSE_{label_b}_filtered"],
            var_name="Metric",
            value_name="Value"
        )
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=melted, x="Metric", y="Value", palette="Set2")
        plt.title("Metrics Comparison", fontsize=14, weight="bold")
        plt.ylabel("Value (Proportion)")
        plt.tight_layout()
        plt.show()

    return merged_df, stats_results

#=== Effect size
def wilcoxon_effect_size_r(x, y):
    """Compute effect size r for Wilcoxon signed-rank test."""
    diffs = x - y
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n == 0:
        return np.nan

    stat, _ = wilcoxon(x, y)
    ranks = rankdata(np.abs(diffs))
    signed_ranks = ranks * np.sign(diffs)
    W = np.sum(signed_ranks[signed_ranks > 0])
    expected_W = n * (n + 1) / 4
    std_W = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (W - expected_W) / std_W
    return z / np.sqrt(n)

# ==== moving files from subfolders
def move_csv_files_to_root(main_folder):
    """
    Moves all CSV files from subfolders into the root of main_folder.

    Args:
        main_folder (str): Path to the top-level folder containing subfolders.
    """
    for root, dirs, files in os.walk(main_folder):
        for file in files:
            if file.endswith(".csv"):
                full_file_path = os.path.join(root, file)

                # Skip files that are already in the root
                if os.path.dirname(full_file_path) == os.path.abspath(main_folder):
                    continue

                dest_path = os.path.join(main_folder, file)

                # Handle name conflict
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(file)
                    i = 1
                    while True:
                        new_name = f"{base}_{i}{ext}"
                        new_dest_path = os.path.join(main_folder, new_name)
                        if not os.path.exists(new_dest_path):
                            dest_path = new_dest_path
                            break
                        i += 1

                shutil.move(full_file_path, dest_path)
                print(f"✅ Moved: {file} → {dest_path}")

    print("\n📁 All CSVs moved to root of:", main_folder)