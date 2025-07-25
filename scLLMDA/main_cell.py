import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import scanpy as sc
import random
import os


gene_embedding = "scLLMDA/out/MosA1_WholeBrainA/embeddings_genome.npz"
np_save = "scLLMDA/out/MosA1_WholeBrainA/embeddings_cell.npy"
process_data = "scLLMDA/data/scATAC/MosA1_WholeBrainA.h5ad"
adata_write = "scLLMDA/out/MosA1_WholeBrainA/embeddings_cell.h5ad"
                
seed = 42

if float(torch.version.cuda) >= 10.2:                           #设置seed
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
random.seed(seed)               
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)


# 自定义数据集类，将嵌入作为输入，细胞数据作为输出
class EmbeddingCellDataset(Dataset):
    def __init__(self, embeddings, cell_data):
        self.embeddings = embeddings
        self.cell_data = cell_data
    def __len__(self):
        return len(self.embeddings)
    def __getitem__(self, index):
        return self.embeddings[index], self.cell_data[index]
    

class RegressionModel(nn.Module):
    def __init__(self, input_size, output_size, hidden_sizes=[512, 256, 128], dropout=0.3, use_reg_cell=False):
        super(RegressionModel, self).__init__()
        self.use_reg_cell = use_reg_cell

        layers = []
        in_features = input_size
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_features = hidden

        self.backbone = nn.Sequential(*layers)
        self.cell_embedding = nn.Linear(hidden_sizes[-1], output_size)

    def get_embedding(self):
        return self.cell_embedding.state_dict()["weight"]

    def forward(self, x):
        x = self.backbone(x)
        x = self.cell_embedding(x)
        if self.use_reg_cell:
            reg = torch.norm(self.cell_embedding.weight, p=2)
        else:
            reg = None
        return x, reg

    



# 测试模型
@torch.no_grad()
def test_model(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []
    for embeddings, cell_data in tqdm(loader, desc="Validating"):
        embeddings = embeddings.to(device)
        cell_data = cell_data.to(device)

        # 前向传播得到输出
        output = model(embeddings)
        #print(output[0].shape)
        #print(output[1].shape)
        output = torch.sigmoid(output[0])  # 使用 Sigmoid 将输出转为概率
        output = output.cpu().numpy()
        cell_data = cell_data.cpu().numpy()

        all_preds.append(output)
        all_labels.append(cell_data)

    # 合并所有预测值和真实值
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    # 计算 AUC 分数
    auc_scores = []
    for i in range(all_labels.shape[1]):
        auc = roc_auc_score(all_labels[:, i], all_preds[:, i])
        auc_scores.append(auc)
    avg_auc = np.mean(auc_scores)
    return avg_auc

def sango_test_model(model, loader):
    
    #compute AUC score on the loader
    
    model.eval()
    all_label = list()
    all_pred = list()

    for it, (seq, target) in enumerate(tqdm(loader)):
        seq = seq.to(device)
        output = model(seq)  # 不再返回 embedding
        output = output.detach()
        output = torch.sigmoid(output).cpu().numpy()
        target = target.numpy().astype(np.int8)
        all_pred.append(output)
        all_label.append(target)

    all_pred = np.concatenate(all_pred, axis=0) # (n_peaks, n_cells)
    all_label = np.concatenate(all_label, axis=0)
    val_auc = list()
    test_inds = range(all_pred.shape[0])
    for i in tqdm(test_inds, desc="Calculating AP"):
        val_auc.append(roc_auc_score(all_label[i], all_pred[i]))
    val_auc = np.array(val_auc)
    return val_auc

# 加载保存的嵌入和细胞数据
saved_data = np.load(gene_embedding)
embeddings = saved_data['embedding_mean']
cell_data = saved_data['cell_data']
reg_weights = 0         # 正则化权重自己设置，可以调节
use_reg_cell=True         #True 使用正则化，False 不使用正则化

# 将数据转换为 PyTorch Dataset
dataset = EmbeddingCellDataset(embeddings, cell_data)

# 划分训练集和验证集 (2000 样本作为验证集)
train_size = len(dataset) - 2000
val_size = 2000
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# 创建 DataLoader
batch_size = 1024
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# 初始化模型
input_size = embeddings.shape[1]  # 输入维度是 embedding 的大小
output_size = cell_data.shape[1]  # 输出维度是细胞数据的大小
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = RegressionModel(input_size=input_size, output_size=output_size, use_reg_cell=use_reg_cell).to(device)

# 定义损失函数和优化器
criterion = nn.BCEWithLogitsLoss()  # 使用 BCEWithLogitsLoss
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 400
patience = 15
best_score =0.0
wait = 0

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for embeddings, cell_data in tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{num_epochs}"):
        embeddings = embeddings.to(device)
        cell_data = cell_data.to(device)
        # 前向传播
        outputs = model(embeddings)
        
        if use_reg_cell:
            loss = criterion(outputs[0], cell_data) + reg_weights * outputs[1]
        #print(cell_data.shape)
        loss = criterion(outputs[0], cell_data)  # 使用 BCEWithLogitsLoss 计算损失

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
 
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

   

embedding = model.get_embedding().detach().cpu().numpy()


np.save(np_save, embedding)  # 保存模型权重为 embedding
print("模型的权重已保存为 embedding")

print("训练完成。")

#读取enmbedding


# 读取 .npy 文件
file_path = np_save
data_embedding = np.load(file_path)

# 查看数据
print(data_embedding)
print("Shape:", data_embedding.shape)  # 查看数组的形状
print("Data type:", data_embedding.dtype)  # 查看数组的数据类型



data=sc.read_h5ad(process_data)
adata = sc.AnnData(
        data_embedding,
        obs=data.obs,
    )
sc.pp.neighbors(adata)
sc.tl.umap(adata)
sc.tl.leiden(adata)
adata.write_h5ad(adata_write)
