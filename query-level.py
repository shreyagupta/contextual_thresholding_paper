import pandas as pd
import numpy as np
import os, sys
import json 
import argparse
import time 

from src.baseline import OSRTRegressor
from src.threshold_guesser import ThresholdGuessBinarizer
from gosdt import GOSDTClassifier
from xgboost import XGBClassifier, XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import ParameterSampler, KFold
import joblib

from collections import OrderedDict
import pykrylov as krylov
from pykrylov.const.tests import REGRESSION_BASE_IMAGE
from pykrylov.util import get_task_context_value
from scipy.stats import norm, randint, uniform, loguniform

from plot_relaxation import get_folder_path, get_scores_df

random_seed = 2025
DOCKER_IMAGE = "hub.tess.io/rzhang5/default:latest"
NUM_CPU_PER_TASK = 10

def set_model_params(method='xgboost'):
    n_estimators = randint(3, 303)
    max_depth = randint(2, 10)
    reg_alpha = loguniform(1e-3, 1e2)
    ccp_alpha = loguniform(1e-5, 0.1)
    max_features = ['sqrt', 'log2', 1]


    if method == "xgboost":
        params_dict = {
            "n_estimators":n_estimators,
            "max_depth":max_depth,
            "reg_alpha":reg_alpha}
    elif method == "catboost":
        params_dict = {
            "n_estimators":n_estimators,
            "max_depth":max_depth}
    elif method == "gbdt":
        params_dict = {
            "n_estimators":n_estimators,
            "max_depth":max_depth,
            "ccp_alpha":ccp_alpha}
    elif method == "rf":
        params_dict = {
            "n_estimators":n_estimators,
            "max_depth":max_depth,
            "ccp_alpha":ccp_alpha,
            "max_features":max_features}
    elif method == 'optree':
        params_dict = {
            "regularization":ccp_alpha,
            "max_depth":max_depth}
    else:
        print("Unsupported method for now...")
        return 

    return params_dict


def get_model_params(method="xgboost", query=1, emb=384, ksigma=10):
    if method == "xgboost":
        model = XGBRegressor(n_jobs=-1) if query > 0 else XGBClassifier(n_jobs=-1)
        params = {
            "n_estimators":int(get_task_context_value("n_estimators")),
            "max_depth":int(get_task_context_value('max_depth')),
            "reg_alpha":get_task_context_value('reg_alpha')}
        print(params)
    elif method == "catboost":
        model = CatBoostRegressor() if query > 0 else CatBoostClassifier()
        params = {
            "n_estimators":int(get_task_context_value("n_estimators")),
            "max_depth":int(get_task_context_value('max_depth'))}
    elif method == "gbdt":
        model = GradientBoostingRegressor() if query > 0 else GradientBoostingRegressor()
        params = {
            "n_estimators":int(get_task_context_value("n_estimators")),
            "max_depth":int(get_task_context_value('max_depth')),
            "ccp_alpha":get_task_context_value('ccp_alpha')}
    elif method == "rf":
        model = RandomForestRegressor(n_jobs=-1) if query > 0 else RandomForestClassifier(n_jobs=-1)
        params = {
            "n_estimators":int(get_task_context_value("n_estimators")),
            "max_depth":int(get_task_context_value('max_depth')),
            "ccp_alpha":get_task_context_value('ccp_alpha'),
            "max_features": get_task_context_value('max_features')}
    elif method == 'optree':
        model = OSRTRegressor(worker_limit=NUM_CPU_PER_TASK) if query > 0 else GOSDTClassifier(worker_limit=NUM_CPU_PER_TASK)
        params = {
            "regularization":int(get_task_context_value("regularization")),
            "depth_budget":int(get_task_context_value('max_depth') + 1)}
    else:
        print("Unsupported method for now...")
        return 

    return model, params 

def get_score_path(params, method="xgboost", query=1, emb=384, ksigma=10):
    result_path = f"/data/ebay-rno/notebooks/rzhang5/results_v1/query-{'item-' if query == 0 else ''}level/relaxation/scores/emb_{emb}/ksigma_{ksigma}/"
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    
    file_name = "-".join(f"{k}_{v}" for k, v in params.items())
    file_name = f"{method}-{file_name}.json"
    result_path = os.path.join(result_path, file_name)

    return result_path

def get_reference_model_params(emb, ksigma, query=1):
    df = get_scores_df(emb, ksigma)
    idx = df['cvscore'].idxmax()
    method, params = df['method'][idx], df['params'][idx]

    if method == "xgboost":
        model = XGBRegressor(n_jobs=-1) if query > 0 else XGBClassifier(n_jobs=-1)
    elif method == "catboost":
        model = CatBoostRegressor() if query > 0 else CatBoostClassifier()
    elif method == "gbdt":
        model = GradientBoostingRegressor() if query > 0 else GradientBoostingRegressor()
    elif method == "rf":
        model = RandomForestRegressor(n_jobs=-1) if query > 0 else RandomForestClassifier(n_jobs=-1)
    else:
        print("Unsupported method for now...")
        return 

    return model, params




def cv_exp(X, y, model):
    print("Start CV experiments")
    kf = KFold(shuffle=True, random_state=random_seed)
    cv_scores = []
    for i, (train_index, test_index) in enumerate(kf.split(X)):
        print("evaluating fold: ", i + 1)
        X_train, y_train = X.iloc[train_index], y.iloc[train_index]
        X_test, y_test = X.iloc[test_index], y.iloc[test_index]
        model.fit(X_train, y_train)
        cv_scores.append(model.score(X_test, y_test))

    return np.mean(cv_scores)


def run_cv_exp(data_path, method="xgboost", query=1, emb=384, ksigma=10):
    query, emb, ksigma = int(query), int(emb), int(ksigma)
    model, params = get_model_params(method=method, query=query, emb=emb, ksigma=ksigma)
    if method != 'optree':
        df = pd.read_parquet(data_path, engine="pyarrow")
        train_idx = df['num_engaged_items'] > 10
        # df = df[train_idx]

        X = df.iloc[:, :-4][train_idx]
        min_rel = df["min_rel"][train_idx]
        std_rel = df["stddev_rel"]
        smooth_val = min(std_rel)
        std_rel.fillna(smooth_val, inplace=True)
        std_rel.replace(0, smooth_val, inplace=True)
        std_rel = df["stddev_rel"][train_idx]
        mean_rel = df['mean_rel'][train_idx]
        num_engaged_items = df['num_engaged_items'][train_idx]

        y = min_rel - ksigma * std_rel / np.sqrt(num_engaged_items)

        model.set_params(**params)
        score = cv_exp(X, y, model)

    results = {"method": method, "params": params}

    results['cvscore'] = score if method != 'optree' else -1

    result_path = get_score_path(params, method=method, query=query, emb=emb, ksigma=ksigma)

    with open(result_path, 'w') as f:
        json.dump(results, f)
    

def get_model_path(params, method="xgboost", query=1, emb=384, ksigma=10):
    result_path = f"/data/ebay-rno/notebooks/rzhang5/results_v1/query-{'item' if query > 0 else ''}-level/relaxation/models/emb_{emb}/ksigma_{ksigma}/"
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    file_name = "-".join(f"{k}_{v}" for k, v in params.items())
    file_name = f"{method}-{file_name}.{'pkl' if method in ['gbdt', 'rf', 'binarizer'] else 'json'}"
    result_path = os.path.join(result_path, file_name)

    return result_path

def save_model(model, params, method="xgboost", query=1, emb=384, ksigma=10):
    result_path = get_model_path(params, method=method, query=query, emb=emb, ksigma=ksigma)

    if (os.path.exists(result_path)): return 

    if method == "xgboost" or method == "catboost":
        model.save_model(result_path)
    elif method == "rf" or method == "gbdt":
        joblib.dump(model, result_path)
    elif method == 'optree':
        result = model.model.json()
        with open(result_path, 'w') as f:
            json.dump(result, f)
    elif method == "binarizer":
        joblib.dump(model, result_path)
    
def load_model(model, params, method="xgboost", query=1, emb=384, ksigma=10):
    result_path = get_model_path(params, method=method, query=query, emb=emb, ksigma=ksigma)
    if method == "xgboost" or method == "catboost":
        model.load_model(result_path)
    elif method == "rf" or method == "gbdt":
        model = joblib.load(result_path)
    elif method == "optree":
        model = OSRTRegressor() if query > 0 else GOSDTClassifier()
        model.load(result_path)
    elif method == "binarizer":
        model = joblib.load(result_path)

    return model

def regression_evaluate(data_path, method="xgboost", query=1, emb=384, ksigma=10):
    query, emb, ksigma = int(query), int(emb), int(ksigma)
    df = pd.read_parquet(data_path, engine="pyarrow")

    X = df.iloc[:, :-4]
    min_rel = df["min_rel"]
    std_rel = df["stddev_rel"]
    smooth_val = min(std_rel)
    std_rel.fillna(smooth_val, inplace=True)
    std_rel.replace(0, smooth_val, inplace=True)
    mean_rel = df['mean_rel']
    num_engaged_items = df['num_engaged_items']

    y = min_rel - ksigma * std_rel / np.sqrt(num_engaged_items)

    train_idx = df['num_engaged_items'] > 10
    test_idx = ~train_idx
    X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    model, params = get_model_params(method=method, query=query, emb=emb, ksigma=ksigma)

    
    model.set_params(**params)
    if method == 'optree':
        ref_model, ref_params = get_reference_model_params(emb, ksigma, query)
        reference_model = ref_model.set_params(**ref_params)
        if (os.path.exists(get_model_path({}, "binarizer", query, emb, ksigma))):
            enc = load_model(_, {}, "binarizer", query, emb, ksigma)
        else:
            enc = ThresholdGuessBinarizer(reference_model=reference_model, random_state=random_seed, column_elimination=True)
            enc.fit(X_train, y_train)

        X_train_pruned = enc.transform(X_train)
        X_test_pruned = enc.transform(X_test)

        save_model(enc, {}, "binarizer", query, emb, ksigma)

        X_train, X_test = X_train_pruned, X_test_pruned
        reference_model.fit(X_train, y_train)
        warm_labels = reference_model.predict(X_train)
        labelsdir = pathlib.Path('/tmp/warm_lb_labels')
        labelsdir.mkdir(exist_ok=True, parents=True)
        labelpath = labelsdir / 'warm_label.tmp'
        labelpath = str(labelpath)
        pd.DataFrame(warm_labels, columns=["class_labels"]).to_csv(labelpath, header="class_labels",index=None)

        model.set_params(minimum_captured_points=X_train.shape[0] // 100, reference_LB=True, path_to_labels=labelpath)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    end = time.perf_counter()
    time_train = end - start 
    
    save_model(model, params, method=method, query=query, emb=emb, ksigma=ksigma)

    start = time.perf_counter()
    score_train = model.score(X_train, y_train)
    score_test = model.score(X_test, y_test)
    end = time.perf_counter()
    time_test = end - start

    result_path = get_score_path(params, method=method, query=query, emb=emb, ksigma=ksigma)
    with open(result_path, 'r') as f:
        results = json.load(f)

    results['score_train'] = score_train
    results['score_test'] = score_test
    results['time_train'] = time_train
    results['time_test'] = time_test

    with open(result_path, 'w') as f:
        json.dump(results, f)

def recall_evaluate(data_path, method="xgboost", query=1, emb=384, ksigma=10):
    query, emb, ksigma = int(query), int(emb), int(ksigma)
    model, params = get_model_params(method=method, query=query, emb=emb, ksigma=ksigma)
    model = load_model(model, params, method=method, query=query, emb=emb, ksigma=ksigma)

    df = pd.read_parquet(data_path, engine="pyarrow")

    X = df.iloc[:, :-4]
    min_rel = df["min_rel"]
    std_rel = df["stddev_rel"]
    smooth_val = min(std_rel)
    std_rel.fillna(smooth_val, inplace=True)
    std_rel.replace(0, smooth_val, inplace=True)
    mean_rel = df['mean_rel']

    num_engaged_items = df['num_engaged_items']

    y = min_rel - ksigma * std_rel / np.sqrt(num_engaged_items)

    if method == 'optree':
        enc = load_model(_, {}, method="binarizer", query=query, emb=emb, ksigma=ksigma)
        X = enc.transform(X)
        
    prediction = model.predict(X)
    
    train_idx = num_engaged_items > 10
    test_idx = ~train_idx

    positive_idx = prediction <= y
    negative_idx = ~positive_idx

    total_engaged_items = np.sum(num_engaged_items)
    train_engaged_items = np.sum(num_engaged_items[train_idx])
    test_engaged_items = total_engaged_items - train_engaged_items

    
    train_positive_items = np.sum(num_engaged_items[train_idx & positive_idx])
    test_positive_items = np.sum(num_engaged_items[test_idx & positive_idx])

    train_negative_idx = train_idx & negative_idx
    test_negative_idx = test_idx & negative_idx
    train_cdf = norm.cdf(prediction[train_negative_idx], loc=mean_rel[train_negative_idx], scale=std_rel[train_negative_idx])
    test_cdf = norm.cdf(prediction[test_negative_idx], loc=mean_rel[test_negative_idx], scale=std_rel[test_negative_idx])

    train_positive_items += np.sum(train_cdf * num_engaged_items[train_negative_idx])
    test_positive_items += np.sum(test_cdf * num_engaged_items[test_negative_idx])

    recall_train = train_positive_items / train_engaged_items
    recall_test = test_positive_items / test_engaged_items
    recall_total = (train_positive_items + test_engaged_items) / total_engaged_items

    result_path = get_score_path(params, method=method, query=query, emb=emb, ksigma=ksigma)
    with open(result_path, 'r') as f:
        results = json.load(f)
    
    results['recall_train_est'] = recall_train
    results['recall_test_est'] = recall_test
    results['recall_total_est'] = recall_total

    with open(result_path, 'w') as f:
        json.dump(results, f)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", action='store_true', default=True)
    parser.add_argument("--ksigma", type=int, default=10)
    parser.add_argument("--emb", type=int, default=0, choices=[0, 128, 384])
    parser.add_argument("--method", type=str, default="xgboost", choices=["xgboost", "catboost", "gbdt", "rf", "optree"])
    
    args = parser.parse_args()

    query = int(args.query)
    ksigma = args.ksigma
    emb = args.emb
    method = args.method 

    data_path = "/data/ebay-rno/notebooks/rzhang5/data/"
    if query > 0:
        data_path += "query-level/oneweek-aggregatedby-query-with-"
    
    if emb > 0:
        data_path += f"bert-embeddings-{emb}.parquet"
    else:
        data_path += "query.parquet"
    
    # df = pd.read_parquet(data_path, engine="pyarrow")
    # train_idx = df['num_engaged_items'] > 10
    # test_idx = ~train_idx

    # X = df.iloc[:, :14]

    # min_rel = df["min_rel"]
    # std_rel = df["stddev_rel"]
    
    # mean_rel = df['mean_rel']
    # num_engaged_items = df['num_engaged_items']

    # y = min_rel - ksigma * std_rel / np.sqrt(num_engaged_items)

    
    # X_train, X_test, y_train, y_test = X[train_idx], X[test_idx], y[train_idx], y[test_idx]

    
    print("Start creating tasks")
    cv_task = krylov.Task(run_cv_exp, args=[data_path, method, query, emb, ksigma], docker_image=DOCKER_IMAGE)
    reg_eval_task = krylov.Task(regression_evaluate, args=[data_path, method, query, emb, ksigma], docker_image=DOCKER_IMAGE)
    eval_task = krylov.Task(recall_evaluate, args=[data_path, method, query, emb, ksigma], docker_image=DOCKER_IMAGE)
    print("Configuring tasks")
    cv_task.add_cpu(NUM_CPU_PER_TASK)
    cv_task.add_memory(100)
    reg_eval_task.add_cpu(NUM_CPU_PER_TASK)
    reg_eval_task.add_memory(100)
    eval_task.add_cpu(NUM_CPU_PER_TASK)
    eval_task.add_memory(100)

    workflow = krylov.Flow(OrderedDict({
        cv_task: [reg_eval_task],
        reg_eval_task: [eval_task]
    }))
    print("Generating paramter sets")
    param_grid = set_model_params(method=method)
    param_list = list(ParameterSampler(param_grid, n_iter=10, random_state=random_seed))
    parallel_wf = krylov.grid_search(obj=workflow, parameters_list=param_list,
                                     start=cv_task, end=eval_task)

    project_name = "query-level"
    experiment_name = f"emb_{emb}-ksigma_{ksigma}-hpt_{method}"
    custom_labels = ['query-level', 'hpt', method]
    ns = os.environ['KRYLOV_NAMESPACE'] if 'KRYLOV_NAMESPACE' in os.environ else 'ebay'
    print('Submitting to namespace %s' % (ns))
    session = krylov.Session(namespace=ns)
    run_id = session.submit_experiment(parallel_wf, project_name, experiment_name, labels=custom_labels)
    print(experiment_name, ", runid: ", run_id)
