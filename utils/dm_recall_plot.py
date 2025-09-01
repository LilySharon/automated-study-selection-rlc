import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ====== Function to split list into sublists of x number of items each and prefix them

def group_files_by_measure(results, measures):
    """
    Groups file paths by detecting the measure (e.g., 1010, 2525) in the filename.

    Args:
        results (list): List of file paths (strings).
        measures (list): List of integers to look for in filenames.

    Returns:
        dict: Keys are 'sublist_<measure>' and values are lists of matching files.
    """
    sublists = {f"sublist_{m}": [] for m in measures}

    for file_path in results:
        filename = os.path.basename(file_path)
        for m in measures:
            if filename.startswith(f"{m}_"):
                sublists[f"sublist_{m}"].append(file_path)
                break  # Stop after first match

    return sublists


def create_recall_dict(results_list, string_replace):
    """
        Parses clustering result CSV files and extracts recall and cluster size statistics
        for the top two clusters by recall, including noise cluster contribution.

        Parameters
        ----------
        results_list : list of str
            A list of file paths to CSV files containing clustering results.
            Each CSV must contain 'Cluster', 'Recall', and 'Cluster_size' columns.
        string_replace : str
            A substring to remove from the file names to create clean dataset identifiers.

        Returns
        -------
        dict
            A dictionary containing the following keys with corresponding lists:

            - 'Dataset': Extracted dataset names from file paths.
            - 'RC1WN': Recall value of the cluster with the highest recall (including noise cluster).
            - 'Recall_2_cluster': Recall value of the second-highest recall cluster.
            - 'Cluster_size_1_c': Size of the top recall cluster.
            - 'Cluster_size_2_c': Size of the second-highest recall cluster.
            - 'Noise_cluster_size': Total size of the noise cluster (cluster ID -1).
            - 'Measures': Measure name derived from `string_replace`.
            - 'RC2WN': Sum of top two recall values.
            - 'CS_2_clusters': Sum of the sizes of the top two recall clusters;
              if only one is present, the size of that one.
        """

    dsn_dict = {
        'Dataset': [],
        'RC1WN': [],
        'Recall_2_cluster': [],
        'Cluster_size_1_c': [],
        'Cluster_size_2_c': [],
        'Noise_cluster_size': [],
        'Measures': [],
        'RC2WN': [],
        'CS_2_clusters': []
    }

    for file in results_list:
        dsn = file.split('/')[-1].split('.')[0].lower().replace(string_replace, '')
        df = pd.read_csv(file)

        # Convert 'Recall' and 'Cluster_size' columns to numeric values
        df['Recall'] = df['Recall'].str.rstrip('%').astype('float')
        df['Cluster_size'] = df['Cluster_size'].str.rstrip('%').astype('float')

        # Get the noise cluster size
        noise_cluster_value = df.loc[df['Cluster'] == -1, 'Cluster_size'].sum()

        # Get the two highest recall clusters (including noise cluster)
        top_2_recall_clusters = df.nlargest(2, 'Recall')

        # First recall and size
        max_recall = top_2_recall_clusters.iloc[0]['Recall']
        cluster_size_1_c = top_2_recall_clusters.iloc[0]['Cluster_size']

        # Second recall and size
        if len(top_2_recall_clusters) > 1:
            second_recall = top_2_recall_clusters.iloc[1]['Recall']
            cluster_size_2_c = top_2_recall_clusters.iloc[1]['Cluster_size']
        else:
            second_recall = 0
            cluster_size_2_c = 0

        dsn_dict['Dataset'].append(dsn)
        dsn_dict['Measures'].append(string_replace.split('_')[0])
        dsn_dict['RC1WN'].append(max_recall)
        dsn_dict['Recall_2_cluster'].append(second_recall)
        dsn_dict['Cluster_size_1_c'].append(cluster_size_1_c)
        dsn_dict['Cluster_size_2_c'].append(cluster_size_2_c)
        dsn_dict['Noise_cluster_size'].append(noise_cluster_value)

    # Compute RC2WN and CS_2_clusters after lists are populated
    dsn_dict['RC2WN'] = [r1 + r2 for r1, r2 in zip(dsn_dict['RC1WN'], dsn_dict['Recall_2_cluster'])]
    dsn_dict['CS_2_clusters'] = [
        c1 + c2 if r2 > 0 else c1
        for c1, c2, r2 in zip(dsn_dict['Cluster_size_1_c'], dsn_dict['Cluster_size_2_c'], dsn_dict['Recall_2_cluster'])
    ]

    return dsn_dict


def recall_perf(df, r1_col, r2_col):
    """
        Evaluates recall performance by counting how many datasets exceed or fall below
        a 95% recall threshold for one-cluster and two-cluster cases, grouped by measure.

        Parameters
        ----------
        df : pandas.DataFrame
            A DataFrame containing recall performance metrics. Must include a 'Measures' column,
            and the columns specified by `r1_col` and `r2_col` for recall values.
        r1_col : str
            The column name for recall values of the top 1 cluster (e.g., 'RC1WN').
        r2_col : str
            The column name for recall values of the top 2 clusters combined (e.g., 'RC2WN').

        Returns
        -------
        pandas.DataFrame
            A summary DataFrame with counts of datasets per measure falling into each category:
            - Recall ≥ 95% for 1 cluster
            - Recall < 95% for 1 cluster
            - Recall ≥ 95% for 2 clusters
            - Recall < 95% for 2 clusters

            Columns:
            - 'Measures'
            - 'recall_1_cluster_ge_95'
            - 'recall_1_cluster_lt_95'
            - 'recall_2_clusters_ge_95'
            - 'recall_2_clusters_lt_95'
        """

    # Create a dictionary to store the counts
    result_dict = {'Measures': [],
                   'recall_1_cluster_ge_95': [],
                   'recall_1_cluster_lt_95': [],
                   'recall_2_clusters_ge_95': [],
                   'recall_2_clusters_lt_95': []}

    # Iterate through each measure
    for measure in df['Measures'].unique():
        # Filter data based on the measure
        measure_data = df[df['Measures'] == measure]

        # Count datasets for recall_1_cluster
        count_ge_95_r1c = len(measure_data[measure_data[r1_col] >= 95])
        count_lt_95_r1c = len(measure_data[measure_data[r1_col] < 95])

        # Count datasets for recall_2_clusters
        count_ge_95_r2c = len(measure_data[measure_data[r2_col] >= 95])
        count_lt_95_r2c = len(measure_data[measure_data[r2_col] < 95])

        # Append counts to the result dictionary
        result_dict['Measures'].append(measure)
        result_dict['recall_1_cluster_ge_95'].append(count_ge_95_r1c)
        result_dict['recall_1_cluster_lt_95'].append(count_lt_95_r1c)
        result_dict['recall_2_clusters_ge_95'].append(count_ge_95_r2c)
        result_dict['recall_2_clusters_lt_95'].append(count_lt_95_r2c)

    return pd.DataFrame(result_dict)


def create_recall_dict_nn(results_list, string_replace):
    """
        Parses clustering result CSVs and extracts recall/cluster size statistics
        for the top two *non-noise* clusters, falling back to the noise cluster if only one exists.

        Parameters
        ----------
        results_list : list of str
            List of file paths to clustering result CSV files.
            Each CSV must include columns: 'Cluster', 'Recall', and 'Cluster_size'.
        string_replace : str
            A substring to remove from each filename to produce a clean dataset name.

        Returns
        -------
        dict
            A dictionary summarizing recall and cluster size metrics for each dataset:

            - 'Dataset': Cleaned dataset identifiers based on filenames.
            - 'RC1NN': Recall of the top non-noise cluster.
            - 'Recall_2_c_cluster_nn': Recall of the second-best non-noise cluster, or 0.0 if not present.
            - 'Cluster_size_1_c_nn': Size of the top non-noise cluster.
            - 'Cluster_size_2_c_nn': Size of the second-best non-noise cluster, or noise cluster size if second cluster is absent.
            - 'Noise_cluster_size': Total size of noise cluster (cluster ID -1).
            - 'Measures': Measure name derived from `string_replace`.
            - 'RC2NN': Sum of RC1NN and Recall_2_c_cluster_nn.
            - 'CS_2_clusters_nn': Sum of top two cluster sizes (excluding noise unless second recall is 0).
    """

    dsn_dict = {
        'Dataset': [],
        'RC1NN': [],
        'Recall_2_c_cluster_nn': [],
        'Cluster_size_1_c_nn': [],
        'Cluster_size_2_c_nn': [],
        'Noise_cluster_size': [],
        'Measures': [],
        'RC2NN': [],
        'CS_2_clusters_nn': []
    }

    for file in results_list:
        dsn = file.split('/')[-1].split('.')[0].lower().replace(string_replace, '')
        df = pd.read_csv(file)

        # Convert 'Recall' and 'Cluster_size' columns to numeric values
        df['Recall'] = df['Recall'].str.rstrip('%').astype(float)
        df['Cluster_size'] = df['Cluster_size'].str.rstrip('%').astype(float)

        # Noise cluster size (sum in case multiple -1 rows exist)
        noise_cluster_value = df.loc[df['Cluster'] == -1, 'Cluster_size'].sum()

        # Exclude noise cluster
        df_filtered = df[df['Cluster'] != -1]

        # Get the top 2 recall clusters (excluding noise)
        top_2_recall_clusters = df_filtered.nlargest(2, 'Recall')

        # Handle case where all rows are noise or filtered out
        if top_2_recall_clusters.empty:
            max_recall = 0.0
            cluster_size_1_c = 0.0
            second_recall = 0.0
            cluster_size_2_c_nn = 0
        else:
            # First (max) recall and cluster size
            max_recall = top_2_recall_clusters.iloc[0]['Recall']
            cluster_size_1_c = top_2_recall_clusters.iloc[0]['Cluster_size']

            # Second-best recall cluster
            if len(top_2_recall_clusters) > 1:
                second_recall = top_2_recall_clusters.iloc[1]['Recall']
                second_cluster_size = top_2_recall_clusters.iloc[1]['Cluster_size']
            else:
                second_recall = 0.0
                second_cluster_size = 0.0

            # If second recall is 0, use noise cluster size instead
            cluster_size_2_c_nn = (
                second_cluster_size if second_recall > 0 else 0
            )

        # Populate dictionary
        dsn_dict['Dataset'].append(dsn)
        dsn_dict['Measures'].append(string_replace.split('_')[0])
        dsn_dict['RC1NN'].append(max_recall)
        dsn_dict['Recall_2_c_cluster_nn'].append(second_recall)
        dsn_dict['Cluster_size_1_c_nn'].append(cluster_size_1_c)
        dsn_dict['Cluster_size_2_c_nn'].append(cluster_size_2_c_nn)
        dsn_dict['Noise_cluster_size'].append(noise_cluster_value)

    # Compute RC2NN and CS_2_clusters_nn
    dsn_dict['RC2NN'] = [
        r1 + r2 for r1, r2 in zip(dsn_dict['RC1NN'], dsn_dict['Recall_2_c_cluster_nn'])
    ]
    dsn_dict['CS_2_clusters_nn'] = [
        c1 + (c2 if r2 > 0 else 0)
        for c1, c2, r2 in zip(
            dsn_dict['Cluster_size_1_c_nn'],
            dsn_dict['Cluster_size_2_c_nn'],
            dsn_dict['Recall_2_c_cluster_nn']
        )
    ]

    return dsn_dict


def create_recall_df(data_list, str_replace, recall_dict_fn):
    """
        Applies a recall extraction function to multiple datasets and combines the results into a single DataFrame.

        Parameters
        ----------
        data_list : list of list of str
            A list where each element is a list of file paths corresponding to a dataset group.
        str_replace : list of str
            A list of strings to be removed from filenames in each dataset group to generate clean dataset names.
            Must be the same length as `data_list`.
        recall_dict_fn : callable
            A function that takes (results_list, string_replace) and returns a recall dictionary
            (e.g., `create_recall_dict` or `create_recall_dict_nn`).

        Returns
        -------
        pandas.DataFrame
            A concatenated DataFrame containing the combined recall metrics for all datasets.
        """

    data_list = data_list
    str_replace = str_replace
    zip_data = zip(data_list, str_replace)
    df_list = []
    for d, m in zip_data:
        recall_data = pd.DataFrame(recall_dict_fn(d, m))
        df_list.append(recall_data)
        df_recall = pd.concat(df_list, ignore_index=True)
    return df_recall


# ========== Plotting Recall

# ==== Barchart

def plot_stacked_bar_chart(measures, recall_1_ge_95, recall_1_lt_95, recall_2_ge_95, recall_2_lt_95,
                           title="Stacked Bar Chart", save_path=None):
    """
    Plots a stacked bar chart for recall data.

    Parameters:
    - measures: List of measure labels (x-axis).
    - recall_1_ge_95: List of counts for 1-cluster recall >= 95%.
    - recall_1_lt_95: List of counts for 1-cluster recall < 95%.
    - recall_2_ge_95: List of counts for 2-cluster recall >= 95%.
    - recall_2_lt_95: List of counts for 2-cluster recall < 95%.
    - title: Title of the chart (default is "Stacked Bar Chart").
    """
    x = np.arange(len(measures))  # the label locations
    width = 0.4  # the width of the bars

    # Use Seaborn color palette
    sns.set_theme(style="whitegrid")
    colors = sns.color_palette("Set2")  # Choosing a vibrant palette

    # Plotting
    fig, ax = plt.subplots(figsize=(12, 6))

    # Stacked bars with improved colors
    ax.bar(x - width / 2, recall_1_ge_95, width, label='1 Cluster, Recall >= 95%', color=colors[0])
    ax.bar(x - width / 2, recall_1_lt_95, width, bottom=recall_1_ge_95, label='1 Cluster, Recall < 95%',
           color=colors[1])

    ax.bar(x + width / 2, recall_2_ge_95, width, label='2 Clusters, Recall >= 95%', color=colors[2])
    ax.bar(x + width / 2, recall_2_lt_95, width, bottom=recall_2_ge_95, label='2 Clusters, Recall < 95%',
           color=colors[3])

    # Labels, title, legend
    ax.set_xlabel('Measures', fontsize=12)
    ax.set_ylabel('Number of Datasets', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(measures, fontsize=10)
    ax.legend()

    # Improving layout
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()


# ==== Heatmap
def plot_recall_heatmap(df, recall_column, recall_level, title, save_path=None):
    """
    Plots a heatmap of datasets achieving a specified recall level grouped by measures.

    Parameters:
    - df: DataFrame containing the data.
    - recall_column: Column name to check the recall level (e.g., 'RC1WN').
    - recall_level: Recall threshold to filter datasets (e.g., 100 or 95).
    - title_prefix: Prefix for the title to describe the recall level (default is "Heatmap").
    """
    # Filter rows based on recall level
    filtered_df = df[df[recall_column] >= recall_level]

    # Create a pivot table for the heatmap
    heatmap_data = filtered_df.pivot_table(
        index='Measures', columns='Dataset', aggfunc='size', fill_value=0
    )

    # Plot heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu", cbar=False, linewidths=.5)

    # Add titles and labels
    # plt.title("Datasets Achieving 100% Recall Including the Noise Cluster", fontsize=14)
    plt.xlabel("Datasets", fontsize=12)
    plt.ylabel("Measures", fontsize=14)  # Increased font size
    plt.yticks(rotation=0, ha='right')  # Rotate y-axis labels
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout(pad=2.0)  # Adjust tight layout padding

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()


# ======= Measuring the Reduction in Screening Effort (RSE)

# === Boxplot
def enhanced_box_plot(
        df,
        title="Boxplot",
        x_col="Measures",
        y_col="RSE",
        figsize=(12, 8),
        save_path=None
):
    """
    Creates an enhanced boxplot using Seaborn with customization options.

    Parameters:
    - df: DataFrame containing the data.
    - title: Title of the plot.
    - x_col: Column to use for the x-axis (default: 'Measures').
    - y_col: Column to use for the y-axis (default: 'RSE').
    - figsize: Tuple specifying figure size.
    - save_path: Optional path to save the plot as an image file.
    """
    plt.figure(figsize=figsize)
    sns.set_theme(style="whitegrid")

    # Ensure x_col is treated as categorical for consistent ordering
    df[x_col] = pd.Categorical(df[x_col])

    # Boxplot
    ax = sns.boxplot(
        data=df,
        x=x_col,
        y=y_col,
        palette="Set2",
        width=0.6,
        fliersize=4,
        linewidth=1.5,
        boxprops={"edgecolor": "black", "linewidth": 1.5},
        whiskerprops={"linewidth": 1.5},
        medianprops={"color": "red", "linewidth": 2},
    )

    # Titles and labels
    ax.set_title(title, fontsize=16, weight="bold")
    ax.set_xlabel(x_col, fontsize=14, labelpad=10)
    ax.set_ylabel(f"{y_col} (Reduction in Screening Effort)", fontsize=14, labelpad=10)

    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()


# ==== Heatmap

def plot_rse_heatmap(subset_df, value_col="RSE", title=None, figsize=(12, 8), cmap="YlGnBu", save_path=None):
    """
    Plots a heatmap of RSE values across datasets and measures.

    Parameters:
    - subset_df: DataFrame with columns ["Dataset", "Measures", value_col]
    - value_col: Column to use as heatmap values (default: "RSE")
    - title: Optional title for the heatmap
    - figsize: Tuple indicating figure size
    - cmap: Color map for the heatmap (default: "YlGnBu")
    """

    # Ensure Measures column is treated as categorical
    subset_df["Measures"] = pd.Categorical(subset_df["Measures"])

    # Pivot table to reshape data for heatmap
    heatmap_data = subset_df.pivot_table(
        index="Dataset", columns="Measures", values=value_col, aggfunc="mean"
    )

    # Plot heatmap
    plt.figure(figsize=figsize)
    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap=cmap,
        linewidths=0.5,
        cbar_kws={"label": value_col}
    )

    # Titles and labels
    if title:
        plt.title(title, fontsize=16, weight="bold")

    plt.xlabel("Measures", fontsize=14, labelpad=10)
    plt.ylabel("Dataset", fontsize=14, labelpad=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()




