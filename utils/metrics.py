import os
import csv
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# === recall cluster computation
def calculate_recall(df_ai, df_doc_info, groupby_column='topic', value_column='label'):
    """
    Calculates recall and cluster size for each topic based on true labels and clustering output.

    Args:
        df_ai (pd.DataFrame): Original dataset with true labels (expects 'title' and 'label' columns).
        df_doc_info (pd.DataFrame): Output from a clustering model (expects 'Document' and 'Topic' columns).
        groupby_column (str): Column name to group by (default is 'topic').
        value_column (str): Column name for ground-truth labels (default is 'label').

    Returns:
        pd.DataFrame: A summary dataframe with columns:
            - Cluster
            - Included / Excluded: string format "[included excluded]"
            - Recall: percentage of included docs among all true positives
            - Cluster_size: percentage of docs in cluster among all docs
    """
    df_combined = pd.DataFrame({
        "title": df_ai["title"].values,
        "document": df_doc_info["Document"].values,
        "topic": df_doc_info["Topic"].values,
        "label": df_ai["label"].values
    })

    TR = len(df_combined)  # Total records
    N = df_combined[df_combined['label'] == 1].shape[0]  # Total included documents (label == 1)

    grouped = df_combined.groupby([groupby_column, value_column]).size().unstack(fill_value=0)

    rows = []
    for cluster, counts in grouped.iterrows():
        included = int(counts.get(1, 0))
        excluded = int(counts.get(0, 0))
        cluster_total = included + excluded

        recall = (included / N) if N > 0 else 0
        cluster_size = (cluster_total / TR) if TR > 0 else 0

        rows.append({
            "Cluster": cluster,
            "Included / Excluded": f"[{included} {excluded}]",
            "Recall": f"{round(recall * 100):.0f}%",
            "Cluster_size": f"{round(cluster_size * 100):.0f}%"
        })

    return pd.DataFrame(rows)


def compute_recall_custom(model_name, df_ai, cluster_labels, dataset_name, min_cluster_size, min_samples, output_dir):
    """
    Computes cluster-wise recall summary and saves it to a CSV file inside model-specific folder.

    Args:
        model_name (str): Model identifier (e.g., 'n2d', 'gcml', 'bertopic').
        df_ai (pd.DataFrame): Original dataset with 'title' and 'label' columns.
        cluster_labels (array-like): Cluster assignments for each sample.
        dataset_name (str): Name of the dataset (used in output filename).
        min_cluster_size (int): Clustering parameter for naming.
        min_samples (int): Clustering parameter for naming.
        output_dir (str): Path to the output directory.

    Returns:
        pd.DataFrame: The generated recall summary.
    """
    df_doc_info = pd.DataFrame({
        "Document": df_ai["title"].values,
        "Topic": cluster_labels,
    })

    df_recall = calculate_recall(df_ai=df_ai, df_doc_info=df_doc_info)

    os.makedirs(output_dir, exist_ok=True)  # Ensure the main output directory exists

    # filename format
    filename = f"{min_cluster_size}_{min_samples}_{dataset_name}.csv"
    recall_path = os.path.join(output_dir, filename)  # Save directly to output_dir

    df_recall.to_csv(recall_path, index=False)
    print(f"📊 {model_name.upper()} Recall saved: {recall_path}")
    return df_recall

# ===== cluster metrics
def cluster_acc(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)
    return cm[row_ind, col_ind].sum() / np.sum(cm)


def evaluate_clusters(true_labels, cluster_labels):
    acc = cluster_acc(true_labels, cluster_labels)
    nmi = normalized_mutual_info_score(true_labels, cluster_labels)
    ari = adjusted_rand_score(true_labels, cluster_labels)
    return acc, nmi, ari

# === saving output into csv files

def write_metrics_csv(model_name, dataset_name, min_cluster_size, min_samples, acc, nmi, ari, output_dir):
    """
    Appends clustering performance metrics (acc, nmi, ari) to a CSV file in a model-specific folder.

    Args:
        model_name (str): Model identifier (e.g., 'n2d', 'gcml', 'bertopic').
        dataset_name (str): Name of the dataset.
        min_cluster_size (int): Clustering parameter.
        min_samples (int): Clustering parameter.
        acc (float): Clustering accuracy.
        nmi (float): Normalized Mutual Information.
        ari (float): Adjusted Rand Index.
        output_dir (str): Path to the output directory.
    """
    os.makedirs(output_dir, exist_ok=True)  # Ensure the main output directory exists

    # Construct filename to include model_name and dataset_name
    metrics_path = os.path.join(output_dir, f"metrics_{model_name}_{dataset_name}.csv")
    write_header = not os.path.exists(metrics_path)

    with open(metrics_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["min_cluster_size", "min_samples", "acc", "nmi", "ari"])
        writer.writerow([min_cluster_size, min_samples, round(acc, 4), round(nmi, 4), round(ari, 4)])


