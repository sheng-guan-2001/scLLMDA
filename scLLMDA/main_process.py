import warnings
warnings.filterwarnings("ignore")
import argparse
import os, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import remove_self_loops, add_self_loops
import scanpy as sc


from dataset import load_ATAC_dataset
from data_utils import load_fixed_splits, adj_mul
import pandas as pd
from tqdm import tqdm
import pickle

#原始
data_dir = "/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/DNABERT-2_output64_no1344_400_3.h5ad"
save_path = "/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1"

#边
input_filename_edge = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/edge.txt'  # 输入文件名
output_filename_source_edge = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/source64_reserve_no1344_400_3/bert/raw/bert_edgelist.txt'  # 输出文件名
output_filename_target_edge = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/target64_reserve_no1344_400_3/bert/raw/bert_edgelist.txt'  # 输出文件名

#特征
output_filename_source_feature = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/source64_reserve_no1344_400_3/bert/raw/bert_docs.txt'  # 输出文件名
output_filename_target_feature = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/target64_reserve_no1344_400_3/bert/raw/bert_docs.txt'  # 输出文件名

#标签
output_filename_source_label = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/source64_reserve_no1344_400_3/bert/raw/bert_labels.txt'  # 输出文件名
output_filename_target_label = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/target64_reserve_no1344_400_3/bert/raw/bert_labels.txt'  # 输出文件名

#索引
output_filename_index = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/source64_reserve_picture/label_mapping_no1344_400_3.pkl'

#batch名
train_name_list = ["MosP1"]
test_name = ["MosM1"]




sample_ratio = 0.1
edge_ratio = 0.0
save_unknown = False
save_rare = False
no_smote = False

#data=sc.read_h5ad(data_dir)
#print(data)
# load and preprocess data
dataset, adata, le, train_shape, test_shape, label_mapping = load_ATAC_dataset(data_dir, train_name_list, test_name, sample_ratio, edge_ratio, save_path, save_unknown, save_rare, no_smote)
#print(train_shape)
#print(test_shape)
#print(adata)
#print(label_mapping)
#print(adata.obs['id'])
#print(adata.obs['cell_label'])


print(adata)
print(adata.obs['CellType'])



adata.write('/data/guansheng/bert+udagcn/out_bert+udagcn/MosM1_MosP1/source64_reserve_picture/MosM1_MosP1_no1344_400_3.h5ad')
with open(output_filename_index, 'wb') as f:
    pickle.dump(label_mapping, f)






#创造边的环境
def convert_edgelist(input_filename, output_filename_source,output_filename_target):
    directory = os.path.dirname(output_filename_source)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)
    directory = os.path.dirname(output_filename_target)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)
    
    # 读取原始的 txt 文件
    with open(input_filename, 'r') as infile:
        lines = infile.readlines()

    with open(output_filename_source, 'w') as outfile_source:
        with open(output_filename_target, 'w') as outfile_target:
    # 处理每一行，替换空格为逗号
            for line in lines:
                # 替换空格为逗号，去掉行尾的换行符并添加新的换行符
                numbers = line.split(' ')
                #print(type(numbers))
                #print(numbers)
                if int(numbers[0]) < train_shape:
                    new_line = line.strip().replace(' ', ',') + '\n'
                    outfile_source.write(new_line)
                else:
                    modified_numbers = [str(int(num) - train_shape) for num in numbers]
                    outfile_target.write(",".join(modified_numbers) + '\n')
    
        

convert_edgelist(input_filename_edge, output_filename_source_edge,output_filename_target_edge)



#特征
numpy_array = dataset.graph['node_feat'].cpu().numpy()

def convert_docs(output_filename_source,output_filename_target):
    directory = os.path.dirname(output_filename_source)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)
    directory = os.path.dirname(output_filename_target)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)

    with open(output_filename_source, 'w') as outfile_source:
        with open(output_filename_target, 'w') as outfile_target:
    # 处理每一行，替换空格为逗号
            i = 0            
            for row in numpy_array:
        # 将每行的元素以逗号分隔并写入文件
                if i < train_shape:
                    outfile_source.write(','.join(map(str, row)) + '\n')# 替换空格为逗号，去掉行尾的换行符并添加新的换行符
                    i += 1
                else:
                    outfile_target.write(','.join(map(str, row)) + '\n')
                    i += 1
                        
convert_docs(output_filename_source_feature,output_filename_target_feature)


data = dataset.label.cpu()
def convert_labels(output_filename_source,output_filename_target):
    numpy_array = data.numpy().astype(int)
    directory = os.path.dirname(output_filename_source)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)
    directory = os.path.dirname(output_filename_target)

# 创建目录，如果目录不存在
    os.makedirs(directory, exist_ok=True)

    with open(output_filename_source, 'w') as outfile_source:
        with open(output_filename_target, 'w') as outfile_target:
    # 处理每一行，替换空格为逗号
            i = 0            
            for row in numpy_array:
                #print(row)
        # 将每行的元素以逗号分隔并写入文件
                if i < train_shape:
                    outfile_source.write(str(row) + '\n')# 替换空格为逗号，去掉行尾的换行符并添加新的换行符
                    i += 1
                else:
                    outfile_target.write(str(row) + '\n')
                    i += 1
                        

convert_labels(output_filename_source_label,output_filename_target_label)




