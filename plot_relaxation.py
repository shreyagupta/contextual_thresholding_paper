import numpy as np 
import pandas as pd
import json, os
import matplotlib.pyplot as plt


colors = {
    "xgboost": {"train": "#E6EAD1", "test":"#9B9C2D"},
    "catboost":{"train": "#D3EEE2", "test":"#2aa371"},
    "gbdt":{"train": "#d2edf9", "test":"#2b9cd7"},
    "rf":{"train": "#efe2ed", "test":"#a977a6"},
    "optree":{"train": "#fce2e1", "test":"#db726b"}
}

markers = {
    "xgboost": 'o',
    "catboost":'o',
    "gbdt":'o',
    "rf":'v',
    "optree": "D"
}


def get_folder_path(query=1, emb=0, ksigma=10):
    path = f"/data/ebay-rno/notebooks/rzhang5/results_v1/query-{'item-' if query == 0 else ''}level/relaxation/scores/emb_{emb}/ksigma_{ksigma}/"

    return path


def get_scores_df(emb, ksigma):
    folder_path = get_folder_path(query=1, emb=emb, ksigma=ksigma)
    df_list = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".json"):
            file_path = os.path.join(folder_path, filename)
            try:
                with open(file_path, 'r') as f:
                    df_list.append(json.load(f))
            except ValueError as e:
                print(f"Warning: Could not read JSON from '{filename}' due to error: {e}")
            except Exception as e:
                print(f"An unexpected error occurred while reading '{filename}': {e}")
    
    if df_list:
        # Concatenate all DataFrames into a single DataFrame
        return pd.DataFrame(df_list)
    else:
        print("No JSON files found for baselines as a reference model for optrees. Please run other methods first.")



def plot_regression_vs_recall(methods, emb=0, ksigma=10, query=1):
    df = get_scores_df(emb=emb, ksigma=ksigma)
    plt.figure(figsize=(8,6))

    for method in methods:
        df_ = df[df['method'] == method]
        score_train = df_['score_train']
        recall_train_est = df_['recall_train_est']
        score_test = df_['score_test']
        recall_test_est = df_['recall_test_est']

        sorted_idx_train = score_train.sort_values().index
        sorted_idx_test = score_test.sort_values().index

        score_train_sorted = score_train.reindex(sorted_idx_train)
        recall_train_est_sorted = recall_train_est.reindex(sorted_idx_train)
        score_test_sorted = score_test.reindex(sorted_idx_test)
        recall_test_est_sorted = recall_test_est.reindex(sorted_idx_test)
        
        valid_idx_train = score_train_sorted > 0
        score_train_sorted = score_train_sorted[valid_idx_train]
        recall_train_est_sorted = recall_train_est_sorted[valid_idx_train]
        valid_idx_test = score_test_sorted > 0
        score_test_sorted = score_test_sorted[valid_idx_test]
        recall_test_est_sorted = recall_test_est_sorted[valid_idx_test]

        plt.plot(score_train_sorted, recall_train_est_sorted, alpha=0.8, linewidth=2, markersize=12, linestyle='dashed', color=colors[method]['train'], marker=markers[method], label=f'{method}_train')
        plt.plot(score_test_sorted, recall_test_est_sorted, alpha=0.8, linewidth=2, markersize=12, linestyle='dashed', color=colors[method]['test'], marker=markers[method], label=f'{method}_test')
        

    plt.xlabel("Regression R2 score")
    plt.ylabel("Classification Recall")
    plt.tight_layout()
    plt.legend()
    plot_path = f'/data/ebay-rno/notebooks/rzhang5/plots/query-{"item-" if query == 0 else ""}level/relaxation/'

    if not os.path.exists(plot_path):
        os.makedirs(plot_path)
    
    plot_path = plot_path + f'emb_{emb}_ksigma_{ksigma}.png'
    plt.savefig(plot_path)
    plt.show()






if __name__ == '__main__':
    embs = [0, 128]
    ksigmas = [10, 1, 20]
    methods = ['xgboost', 'catboost', 'gbdt', 'rf']

    for emb in embs:
        for ksigma in ksigmas:
            plot_regression_vs_recall(methods, emb=emb, ksigma=ksigma)  