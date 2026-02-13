from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import pandas as pd

BATCH_SIZE = 4096

class Encoder:
    """
    Encoder for string features
    """
    def __init__(self, method='bert', dim=None):
        self.method = method
        self.dim = dim
        
    def fit(self, df):
        
        if self.method == 'bert':
            return self.create_embeddings(df)
        elif self.method == 'word2vec':
            pass 
        elif self.method == 'tfidf':
            pass 
        elif self.method == 'label':
            pass
        elif self.method == 'hashing':
            pass 
        else:
            print("Unsupported method: ", self.method)
            
    
    def create_embeddings(self, df):
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda', cache_folder="/home/rzhang5/.cache/huggingface/")
        pool = model.start_multi_process_pool()
        print(f"Number of processes (GPUs/CPUs): {len(pool['processes'])}")


        emb_df = pd.DataFrame(index=range(len(df)))
        emb_df_lst = []
        emb_df_lst.append(emb_df)
        
        if len(df.shape) == 1:
            df = df.to_frame()
            
        for col in df.columns:
            col_lst = df[col].fillna('').astype(str).tolist()
            embeddings = model.encode_multi_process(
                col_lst,
                pool,
                batch_size=BATCH_SIZE,
                show_progress_bar=True
            )
            if self.dim < 384:
                pca = PCA(n_components=self.dim)
                embeddings = pca.fit_transform(embeddings)

            emb_df = pd.DataFrame(embeddings, columns=[f'{col}_emb_{i}' for i in range(embeddings.shape[1])])
            emb_df_lst.append(emb_df)
        
        return pd.concat(emb_df_lst, axis=1)
