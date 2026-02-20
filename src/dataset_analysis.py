import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# Imports from your local project structure
from src.utils import *
from src.config import *

def load_datasets() -> list[pd.DataFrame]:
    """Loads all .csv datasets to a list of pandas dataframes."""
    dataframes_list = []
    for dataset_name in datasets:
        file_path = os.path.join(base_dir, f"{dataset_name}.csv")
        dataframes_list.append(pd.read_csv(file_path, index_col=False))
    return dataframes_list

def draw_boxplots(word_length_lists, labels, ax, title=''):
    ax.boxplot(word_length_lists, showfliers=False)
    ax.set_xticks([x + 1 for x in range(len(labels))])
    ax.set_xticklabels(labels, rotation=20, ha='right')
    ax.set_title(title)

def get_stats_dict(label, data, category):
    """Calculates stats including both Min and P5."""
    p5, p25, p50, p75, p95, p99 = np.percentile(data, [5, 25, 50, 75, 95, 99])
    
    return {
        "Dataset": label,
        "Type": category,
        "Mean": round(np.mean(data), 2),
        "Min": np.min(data),
        "P5": round(p5, 1),
        "P25 (Q1)": p25,
        "P50 (Median)": p50,
        "P75 (Q3)": p75,
        "P95": p95,
        "P99": p99,
        "Max": np.max(data),
        "IQR": p75 - p25
    }

def analyze():
    dfs = load_datasets()
    question_length_lists = []
    best_answer_length_lists = []
    all_stats_records = []

    # Helper to get ID column or fallback to index
    def get_sample_id(df, idx):
        return df.loc[idx, 'id'] if 'id' in df.columns else f"Row {idx}"

    print("\n--- Analyzing Datasets & Identifying Outliers ---\n")

    for label, df in tqdm(zip(labels, dfs), total=len(labels)):
        
        # 1. Measure lengths
        if label == 'BELEBELE':
            q_lens = measure_token_lengths(df, 'question')
            c_lens = measure_token_lengths(df, 'flores_passage')
            current_q_lengths = [x + y for x, y in zip(q_lens, c_lens)]
        else:
            current_q_lengths = measure_token_lengths(df, 'question')

        current_a_lengths = measure_token_lengths(df, 'best_answer')

        # Attach lengths to the dataframe temporarily for ID lookup
        df['temp_q_len'] = current_q_lengths
        df['temp_a_len'] = current_a_lengths

        # 2. Find Outliers (Length 1)
        len1_qs = df[df['temp_q_len'] == 1]
        len1_as = df[df['temp_a_len'] == 1]

        # 3. Find Max Sample IDs
        max_q_idx = df['temp_q_len'].idxmax()
        max_a_idx = df['temp_a_len'].idxmax()

        # --- Print Highlights ---
        print(f"\n[{label}] Highlights:")
        print(f"  - Max Question Length: {df['temp_q_len'].max()} (ID: {get_sample_id(df, max_q_idx)})")
        print(f"  - Max Answer Length:   {df['temp_a_len'].max()} (ID: {get_sample_id(df, max_a_idx)})")
        
        if not len1_qs.empty:
            print(f"  - Samples with Q-Length 1 (IDs): {df.loc[len1_qs.index[:5]].apply(lambda x: get_sample_id(df, x.name), axis=1).tolist()}")
        if not len1_as.empty:
            print(f"  - Samples with A-Length 1 (IDs): {df.loc[len1_as.index[:5]].apply(lambda x: get_sample_id(df, x.name), axis=1).tolist()}")

        # 4. Record statistics for Excel
        all_stats_records.append(get_stats_dict(label, current_q_lengths, "Question"))
        all_stats_records.append(get_stats_dict(label, current_a_lengths, "Answer"))

        question_length_lists.append(current_q_lengths)
        best_answer_length_lists.append(current_a_lengths)

    # --- Export to Excel ---
    stats_df = pd.DataFrame(all_stats_records)
    try:
        stats_df.to_excel("dataset_length_statistics.xlsx", index=False)
        print(f"\n[Success] Detailed statistics exported to dataset_length_statistics.xlsx")
    except:
        stats_df.to_csv("dataset_length_statistics.csv", index=False)
        print(f"\n[Notice] Saving as CSV instead of Excel.")

    # --- Visualization Section ---
    
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    axs = axs.flatten()

    draw_boxplots(question_length_lists[:2], labels[:2], ax=axs[0], title='Long Question Datasets')
    draw_boxplots(question_length_lists[2:], labels[2:], ax=axs[1], title='Short Question Datasets')
    draw_boxplots([best_answer_length_lists[0], best_answer_length_lists[2]],
                  [labels[0], labels[2]], ax=axs[2], title='Long Answer Datasets')

    short_idx = [1] + list(range(3, len(labels)))
    draw_boxplots([best_answer_length_lists[i] for i in short_idx],
                  [labels[i] for i in short_idx],
                  ax=axs[3], title='Short Answer Datasets')

    fig.suptitle('Boxplots for Question and Answer Lengths', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('combined_boxplots.svg')
    plt.show()

if __name__ == "__main__": analyze()
