import argparse
import os
import sys
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.metrics import roc_auc_score
import scanpy as sc
#添加路径
import dataset_bert


genome = "/home/guansheng/code/SANGO-main/SANGO/CACNN/genome/mm10.fa.h5"
ds = dataset_bert.saveSingleCellDataset(dataset_bert.load_adata("/data/guansheng/bert+udagcn/same_domain/MosM1_MosP1.h5ad"), seq_len=1344, genome=genome)
embedding_path = "/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/embeddings_genome_no1344.npz"
#print("end")

'''
print("start")
adata = sc.read_h5ad("/home/guansheng/code/SANGO-main copy/preprocessed_data/MosP1_PreFrontalCortex.h5ad")
print(adata)
print("end")
'''

for i in range(len(ds)):
    #print(len(ds))
    embedding, cell_data, *_ = ds[i]  
#没 100 打印一次i
    
    if i % 100 == 0:
        print(i)
        


    
ds.save_all_data(embedding_path)

saved_data = np.load(embedding_path)
print("嵌入形状:", saved_data['embedding_mean'].shape)  # 检查嵌入的形状



'''

for i in range(len(ds)):
    #print(len(ds))
    embedding, cell_data, *_ = ds[i]  
#没 100 打印一次i
    if i % 100 == 99:
        print(i)
        break

'''
