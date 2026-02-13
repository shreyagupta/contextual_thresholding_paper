#!/opt/conda/bin/python
import sys
import pykrylov
import pykrylov.ems as experiment
import pandas as pd
from collections import OrderedDict
from pykrylov.util import get_task_context_value
# from sentence_transformers import SentenceTransformer
import pandas as pd
import torch 
from src.encoder import Encoder

# BATCH_SIZE = 8192

# class Encoder:
#     """
#     Encoder for string features
#     """
#     def __init__(self, method='bert'):
#         self.method = method
        
#     def fit(self, df):
        
#         if self.method == 'bert':
#             return self.create_embeddings(df)
#         elif self.method == 'word2vec':
#             pass 
#         elif self.method == 'tfidf':
#             pass 
#         elif self.method == 'label':
#             pass
#         elif self.method == 'hashing':
#             pass 
#         else:
#             print("Unsupported method: ", self.method)
            
    
#     def create_embeddings(self, df):
#         model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
#         pool = model.start_multi_process_pool()
#         print(f"Number of processes (GPUs/CPUs): {len(pool['processes'])}")


#         emb_df = pd.DataFrame(index=range(len(df)))
#         emb_df_lst = []
#         emb_df_lst.append(emb_df)
        
#         if len(df.shape) == 1:
#             df = df.to_frame()
            
#         for col in df.columns:
#             col_lst = df[col].fillna('').astype(str).tolist()
#             embeddings = model.encode_multi_process(
#                 col_lst,
#                 pool,
#                 batch_size=BATCH_SIZE,
#                 show_progress_bar=True
#             )
#             emb_df = pd.DataFrame(embeddings, columns=[f'{col}_emb_{i}' for i in range(embeddings.shape[1])])
#             emb_df_lst.append(emb_df)
        
#         return pd.concat(emb_df_lst, axis=1)

    
def create_embeddings(method="bert", dim=384):
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} Name: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / (1024**3):.2f} GB")
    else:
        print("CUDA is not available. Model will run on CPU, return")
        return 

    df = pd.read_parquet("/data/ebay-rno/notebooks/rzhang5/data/query-level/oneweek-aggregatedby-query-with-query.parquet", engine="pyarrow")
    # print(df.shape)
    # parameters = experiment.get_parameters()

    # method = parameters['method']
    encoder = Encoder(method=method, dim=dim)

    emb_df = encoder.fit(df['Search_Activity_query_decoded'])
 
    min_rel = df['min_rel']
    num_engaged_items = df['num_engaged_items']
    std_rel = df['stddev_rel']
    mean_rel = df['mean_rel']

    df.drop(columns=['Search_Activity_query_decoded', 'min_rel', 'num_engaged_items', 'stddev_rel', 'mean_rel'], inplace=True)
    df = pd.concat([df, emb_df, num_engaged_items, min_rel, std_rel, mean_rel], axis=1)

    df.to_parquet(f"/data/ebay-rno/notebooks/rzhang5/data/query-level/oneweek-aggregatedby-query-with-{method}-embeddings-{dim}.parquet", engine="pyarrow")

def check_params():
    from xgboost import XGBClassifier, XGBRegressor
    from catboost import CatBoostRegressor
    from osrt import OSRT
    from gosdt import GOSDTClassifier
    
    parameters = experiment.get_parameters()
    depth = get_task_context_value("dim")
    try:
        from importlib import metadata
    except ImportError:
    # Fallback for Python < 3.8
        import importlib_metadata as metadata

    try:
        version = metadata.version('datasets')
        print(f"datasets package version: {version}")
    except metadata.PackageNotFoundError:
        print("The 'datasets' package is not installed.")
    
    from sentence_transformers import SentenceTransformer

def end_task():
    print("this is the end of task")
if __name__ == '__main__':
    import os
    import pykrylov as krylov
    from pykrylov.sku import GPU_V100_T2
    from collections import OrderedDict
    project_name = "rzhang"
    
    #optional  
    experiment_name = "create-embeddings-query-level"
    parameters = {'method': "bert"}
    custom_labels = ['query-level', 'data-prepare']
    ns = os.environ['KRYLOV_NAMESPACE'] if 'KRYLOV_NAMESPACE' in os.environ else 'ebay'
    print('Submitting to namespace %s' % (ns))

    # task = krylov.Task(check_params, docker_image="hub.tess.io/rzhang5/default:latest")
    # task2 = krylov.Task(end_task, docker_image="hub.tess.io/rzhang5/default:latest")
    # task.add_directory("./src/")
    # task2.add_directory("./src/")
    # task.run_on_gpu(quantity=2)
    # task.add_cpu(16)
    # task.add_memory(200)

    # sequential_workflow = krylov.Flow(OrderedDict({
    #     task: [task2],
    # }))
    # parameters_list = krylov.parameter_grid({'learning_rate': [0.1], 'dim': [100, 200]})
    # parallel_wf = krylov.grid_search(obj=sequential_workflow, parameters_list=parameters_list,
    #                                  start=task, end=task)


    session = krylov.Session(namespace=ns)
    # run_id = session.submit_experiment(parallel_wf, project_name, experiment_name, parameters, custom_labels)

    create_embeddings(dim=128)
    sys.exit()
    # Create a session
    # session = krylov.Session(namespace=ns)

    task_1 = krylov.Task(create_embeddings, args=['bert', 128], docker_image="hub.tess.io/rzhang5/default:latest")
    task_1.add_directory("./src/")
    task_1.add_directory("/home/rzhang5/.cache/huggingface/")
    task_1.run_on_gpu(quantity=2)
    task_1.add_cpu(16)
    task_1.add_memory(200)
    
    # Request CPU and Memory

    run_id = session.submit_experiment(task_1, project_name, experiment_name, parameters, custom_labels)
    # print(run_id)

    # Print task log directory
    # print(task_1.get_working_directory())