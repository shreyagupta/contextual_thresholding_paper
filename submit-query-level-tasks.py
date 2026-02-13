import os, json, time, itertools 
import numpy as np

def submit_tasks(emb, ksigma, method):
    command = f"python query-level.py --query --emb {emb} --ksigma {ksigma} --method {method}"
    shFileName = "py_run.sh"

    shFile = ["#!/bin/bash", 
            command]

    with open(shFileName, 'w') as f:
        f.write('\n'.join(shFile))

    os.system("bash py_run.sh")

if __name__ == "__main__":
    embs = [128]
    ksigmas = [10, 1, 20]
    methods = ['xgboost', 'catboost', 'gbdt', 'rf']

    time.sleep(3600)
    for emb in embs:
        for ksigma in ksigmas:
            for method in methods:
                submit_tasks(emb, ksigma, method)
