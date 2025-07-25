# coding=utf-8
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from argparse import ArgumentParser
from dual_gnn.cached_gcn_conv import CachedGCNConv    
from dual_gnn.dataset.DomainData import DomainData
from dual_gnn.ppmi_conv import PPMIConv
import random
import numpy as np
import torch
import torch.functional as F
from torch import nn
import torch.nn.functional as F
import itertools
from sklearn.metrics import f1_score
from torch.cuda.amp import GradScaler 
import scanpy as sc
import anndata
import pickle
from anndata import AnnData

batch_embedding_path = '/home/guansheng/code/SANGO-main copy/out_bert/MosM1_WholeBrainB/source64_reserve_picture/MosM1_WholeBrainB_no1344_400_3.h5ad'
embedding_path = '/home/guansheng/code/SANGO-main copy/out_bert/MosM1_WholeBrainB/source64_reserve_picture/embedding_16.h5ad'

# 计算宏平均F1分数
def compute_macro_f1(preds, labels):
    """
    计算宏平均F1分数
    :param preds: 预测标签
    :param labels: 真实标签
    :return: 宏平均F1分数
    """
    return f1_score(labels.cpu(), preds.cpu(), average='macro')  # 使用cpu()确保在计算时没有GPU数据，真实标签就可以看出是什么类别


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

parser = ArgumentParser()
parser.add_argument("--source", type=str, default='bert')                #可以更改数据库的名字的
parser.add_argument("--target", type=str, default='bert')
parser.add_argument("--name", type=str, default='UDAGCN')
parser.add_argument("--seed", type=int,default=500)
parser.add_argument("--UDAGCN", type=bool,default=True)
parser.add_argument("--encoder_dim", type=int, default=16)
parser.add_argument("--path_len", type=int, default=3)
parser.add_argument("--lr", type=float, default=3e-3)
parser.add_argument("--epochs", type=int, default=200)
parser.add_argument("--patience", type=int, default=200)
parser.add_argument("--weight", type=int, default=2)
#parser.add_argument("--lambda_grl", type=int, default=3)
parser.add_argument("--epoch_end", type=int, default=22)


args = parser.parse_args()
seed = args.seed
use_UDAGCN = args.UDAGCN                    #True
encoder_dim = args.encoder_dim                  #默认维度16
path_len = args.path_len
lr = args.lr
epochs = args.epochs
patience = args.patience
weight = args.weight
#lambda_grl = args.lambda_grl
epoch_end = args.epoch_end



id = "source: {}, target: {}, seed: {}, UDAGCN: {}, encoder_dim: {}"\
    .format(args.source, args.target, seed, use_UDAGCN,  encoder_dim)           #表明训练信息

#print(id)

rate = 0.0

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


dictory_idx = '/data/guansheng/bert+udagcn/out_bert+udagcn/MosA1_MosM1/source64_picture/label_mapping_no1344_400_3.pkl'

classes = None
dataset = DomainData("/home/guansheng/code/SANGO-main copy/out_bert/MouseBrain(10x)_WholeBrainB/source64_reserve_no1344_400_3/{}".format(args.source), name=args.source)        #创建数据库的类，传入两个参数，一个文件地址，文件的姓名
source_data = dataset[0]
#print(source_data)
#print(type(source_data))
#print(dataset.num_features)
#dataset

source_classes = dataset.num_classes
#print(dataset.num_classes)


dataset = DomainData("/home/guansheng/code/SANGO-main copy/out_bert/MouseBrain(10x)_WholeBrainB/target64_reserve_no1344_400_3/{}".format(args.target), name=args.target)

#使class的数量统一
target_classes = dataset.num_classes
print(dataset.num_classes)
if target_classes > source_classes:
       classes = target_classes
else :
    classes = source_classes


target_data = dataset[0]
#print(target_data)

#dataset2 = DomainData("/home/guansheng/code/SANGO-main copy/UDAGCN_data_Mo/source/{}".format(args.source), name=args.source).process_test()

source_data = source_data.to(device)        #Data(x=[12240, 64], edge_index=[2, 53199], y=[12240], train_mask=[12240], val_mask=[12240], test_mask=[12240])
target_data = target_data.to(device)        #Data(x=[877, 64], edge_index=[2, 3599], y=[877], train_mask=[877], val_mask=[877], test_mask=[877])
#print(target_data.y.shape)
#print(source_data.y.shape)
#print(target_data.y)
#print(source_data.y[0:10])


class GNN(torch.nn.Module):                                         #继承基类torch.nn.Module
    def __init__(self, base_model=None, type="gcn", **kwargs):          
        super(GNN, self).__init__()

        if base_model is None:                                          #是gcn就没有初始的偏执量
            '''
            param_a = nn.Parameter(torch.randn(64, 128))
            param_b = nn.Parameter(torch.randn(128))
            param_c = nn.Parameter(torch.randn(128,16))
            param_d = nn.Parameter(torch.randn(16))
            weights = [param_a, param_c]
            biases = [param_b, param_d]
            '''
            weights = [None, None]
            biases = [None, None]
            
        else:                                                               #ppmi有初始的偏执量
            weights = [conv_layer.weight for conv_layer in base_model.conv_layers]
            biases = [conv_layer.bias for conv_layer in base_model.conv_layers]


        self.dropout_layers = [nn.Dropout(0.1) for _ in weights]                #防止过拟合用的，每一层随机丢弃参数
        self.type = type                                                    #存储卷积种类

        model_cls = PPMIConv if type == "ppmi" else CachedGCNConv                   #使用什么卷积模块

        self.conv_layers = nn.ModuleList([                                  #每个图中有两层,这两个层都是自己定义的类
            model_cls(dataset.num_features, 100,                                #这个相当于初始化  
                     weight=weights[0],                                             #
                     bias=biases[0],
                      **kwargs),
            model_cls(100, encoder_dim,
                     weight=weights[1],
                     bias=biases[1],
                      **kwargs)
        ])

    def forward(self, x, edge_index, cache_name):                                   #一传入数据就会开始使用
        for i, conv_layer in enumerate(self.conv_layers):               #i是第几层卷积
            x = conv_layer(x, edge_index, cache_name)                       #调用PPMIConv或CachedGCNConv他们的forward函数
            if i < len(self.conv_layers) - 1:
                x = F.relu(x)
                x = self.dropout_layers[i](x)
        return x


class GradReverse(torch.autograd.Function):                         
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.neg() * rate
        return grad_output, None


class GRL(nn.Module):                                                   #梯度反转实现函数
    def forward(self, input):
        return GradReverse.apply(input)


loss_func = nn.CrossEntropyLoss().to(device)            #损失函数
#loss_func = nn.CrossEntropyLoss(label_smoothing=0.1).to(device)

encoder = GNN(type="gcn").to(device)                        #上一个gcn
if use_UDAGCN:                                                  #下面一个gcn
    ppmi_encoder = GNN(base_model=encoder, type="ppmi", path_len = path_len).to(device)




cls_model = nn.Sequential(
    nn.Linear(encoder_dim, classes),                    #把16转化成分类的维数
).to(device)


domain_model = nn.Sequential(                                           #域分类的模型
    GRL(),                                                  #只是定义了还没传数据使用
    nn.Linear(encoder_dim, 40), 
    nn.ReLU(),
    nn.Dropout(0.1),
    nn.Linear(40, 2),
).to(device)



'''
class DomainClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=[40], dropout=0.1):
        super(DomainClassifier, self).__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

domain_model = nn.Sequential(
    GRL(),
    DomainClassifier(encoder_dim, hidden_dims=[40,16], dropout=0.1)
).to(device)
'''



def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    source: (n_samples, feature_dim)
    target: (n_samples, feature_dim)
    """
    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    
    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)
    
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    
    return sum(kernel_val) / len(kernel_val)
def sample_tensors(source, target):
    n_samples = min(source.size(0), target.size(0))
    source_indices = torch.randperm(source.size(0))[:n_samples]
    target_indices = torch.randperm(target.size(0))[:n_samples]
    return source[source_indices], target[target_indices]
def mmd_loss(source, target):
    """
    source: (n_samples, feature_dim)
    target: (n_samples, feature_dim)
    """
    batch_size = source.size(0)
    kernels = gaussian_kernel(source, target)
    
    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]
    
    loss = torch.mean(XX + YY - XY - YX)
    return loss


'''
class Attention(nn.Module):
    def __init__(self, in_channels):                                        #一般来说这里的in_channels是16维度
        super().__init__()
        self.dense_weight = nn.Linear(in_channels, 1)
        self.dropout = nn.Dropout(0.1)


    def forward(self, inputs):
        stacked = torch.stack(inputs, dim=1)
        weights = F.softmax(self.dense_weight(stacked), dim=1)
        outputs = torch.sum(stacked * weights, dim=1)
        return outputs


'''

class Attention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Linear(in_channels, in_channels)
        self.value_proj = nn.Linear(in_channels, in_channels)

    def forward(self, inputs):
        stacked = torch.stack(inputs, dim=1)    # [batch_size, num_inputs, hidden_dim]
        Q = self.query_proj(stacked)           # [batch_size, num_inputs, hidden_dim]
        K = self.key_proj(stacked)             # [batch_size, num_inputs, hidden_dim]
        V = self.value_proj(stacked)           # [batch_size, num_inputs, hidden_dim]

        attention_scores = (Q @ K.transpose(-2, -1)) / (Q.size(-1) ** 0.5)  # scaled dot-product
        attention_weights = F.softmax(attention_scores, dim=-1)

        attended = attention_weights @ V
        outputs = attended.sum(dim=1)  # sum over num_inputs
        return outputs




        

att_model = Attention(encoder_dim).cuda()                                       #定义attention的类，传入参数为16维度



'''
encoder = GNN(type="gcn").to(device)                        #上一个gcn
if use_UDAGCN:                                                  #下面一个gcn
    ppmi_encoder = GNN(base_model=encoder, type="ppmi", path_len = path_len).to(device)

cls_model = nn.Sequential(
nn.Linear(encoder_dim, dataset.num_classes),                    #把16转化成分类的维数
).to(device)

domain_model = nn.Sequential(                                           #域分类的模型
GRL(),                                                  #只是定义了还没传数据使用
nn.Linear(encoder_dim, 40), 
nn.ReLU(),
nn.Dropout(0.1),
nn.Linear(40, 2),
).to(device)

att_model = Attention(encoder_dim).cuda()

'''




models = [encoder, cls_model, domain_model]                                         #普通的gcn三个模型
if use_UDAGCN:                                                              #如果使用use_UDAGCN的话model需要扩充两个模型
    models.extend([ppmi_encoder, att_model])

params = itertools.chain(*[model.parameters() for model in models])                     #把模型中的各个参数展平，估计是一起训练                
optimizer = torch.optim.Adam(params, lr=lr)
                                   #使用 Adam 优化器，学习率为 0.003

'''
scaler = GradScaler()
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer,
            mode="max",
            factor=0.9,
            patience=2,
            min_lr=1e-7
        )
'''


def gcn_encode(data, cache_name, mask=None):
    encoded_output = encoder(data.x, data.edge_index, cache_name)           #一个name
    #print(encoded_output.shape)
    if mask is not None:
        encoded_output = encoded_output[mask.to(torch.bool)]
    return encoded_output


def ppmi_encode(data, cache_name, mask=None):
    encoded_output = ppmi_encoder(data.x, data.edge_index, cache_name)
    if mask is not None:
        encoded_output = encoded_output[mask.to(torch.bool)]
    return encoded_output


def encode(data, cache_name, mask=None):                    #三件事情  普通gcn  ppmi   注意力机制    (普通gcn，ppmi)会分别调用上面两个函数
    gcn_output = gcn_encode(data, cache_name, mask)
    if use_UDAGCN:
        ppmi_output = ppmi_encode(data, cache_name, mask)
        outputs = att_model([gcn_output, ppmi_output])
        return outputs
    else:
        return gcn_output

def predict(data, cache_name, mask=None):
    encoded_output = encode(data, cache_name, mask)
    #print('encoded_output')
    #print(encoded_output.shape)                16维度
    logits = cls_model(encoded_output) 
    #print(logits)
    #print(type(logits))
    #print(logits.shape)
    return logits                           #如果是测试的文件[1698, 6]


def evaluate(preds, labels):
    corrects = preds.eq(labels)
    accuracy = corrects.float().mean()
    macro_f1 = compute_macro_f1(preds, labels)
    return accuracy, macro_f1

pre_source = None
pre_test = None

def test(data, cache_name, mask=None):
    for model in models:
        model.eval()
    logits = predict(data, cache_name, mask)
    preds = logits.argmax(dim=1)                #概率最大
    global pre_source,pre_test
    if cache_name == 'source':
        pre_source = preds
    else:
        pre_test = preds
    #print("掩码")
    labels = data.y if mask is None else data.y[mask.to(torch.bool)]
    #print(labels.shape)
    accuracy, macro_f1 = evaluate(preds, labels)

    return accuracy, macro_f1


embedding_train = None
embedding_test = None


epochs = args.epochs
def train(epoch):
    for model in models:                                        #models中有5个模型，有的模型不止一层,把所有的模型都设置成train的模式
        model.train()
    optimizer.zero_grad()                               #优化器梯度清零

    global rate                                             #上面定义的rate变量，用于梯度反转的强度
    #p = float(epoch) / args.epochs
    #rate = 2. / (1. + np.exp(-10. * p)) - 1
    
    rate = min((epoch + 1) / epochs, 0.05)                          #最大值为0.05
    #rate = 0.05

    #一共生成四种embedding，再进行统一
    encoded_source = encode(source_data, "source")                      #上面encode的函数， source_data是源图gcn数据结构
    encoded_target = encode(target_data, "target")                          #target_data目标图
    
    global embedding_train, embedding_test
    embedding_train = encoded_source
    embedding_test = encoded_target

    #print('encoded_target')
    #print(encoded_target.shape)
    source_logits = cls_model(encoded_source)                                   #分类，16变6全连接层


    # use source classifier loss:
    cls_loss = loss_func(source_logits, source_data.y)          #损失函数了 ，使用标签的损失
    #print("Epoch: {}, loss: {}".format(epoch,cls_loss))            #输出loss       

    for model in models:
        for name, param in model.named_parameters():                                #一共5个model, name返回model中的名字，param返回张量
            if "weight" in name:                                                #model中就有5个模型
                cls_loss = cls_loss                                #把每一个参数都加上很小的系数
                #print("使用正则")
                #cls_loss = cls_loss
            #print("name:{}".format(name))
            #print(param)
            #print(type(param))
        #print("next")
    
    '''
    with torch.no_grad():
        target_logits_for_pseudo = cls_model(encoded_target)
        target_pseudo_labels = target_logits_for_pseudo.argmax(dim=1)    # 取最大概率对应的类别
        pseudo_confidence = F.softmax(target_logits_for_pseudo, dim=1).max(dim=1)[0]  # 最大类别的概率

    confidence_threshold = 0.9  # 可以调
    confident_mask = pseudo_confidence > confidence_threshold

    if confident_mask.sum() > 0:
        # 只对置信度高的样本计算loss
        confident_target_logits = target_logits_for_pseudo[confident_mask]
        confident_pseudo_labels = target_pseudo_labels[confident_mask]
        pseudo_loss = loss_func(confident_target_logits, confident_pseudo_labels)
    else:
        pseudo_loss = 0.0
    '''
    

    if use_UDAGCN:
        # use domain classifier loss:
        source_domain_preds = domain_model(encoded_source)
        target_domain_preds = domain_model(encoded_target)

        source_domain_cls_loss = loss_func(                                                 #把域训练的结果，和全0，1进行训练
            source_domain_preds,                                    
            torch.zeros(source_domain_preds.size(0)).type(torch.LongTensor).to(device)
        )
        target_domain_cls_loss = loss_func(
            target_domain_preds,
            torch.ones(target_domain_preds.size(0)).type(torch.LongTensor).to(device)
        )
        loss_grl = source_domain_cls_loss + target_domain_cls_loss
        #loss_grl = lambda_grl * source_domain_cls_loss + (1 - lambda_grl) * target_domain_cls_loss
        loss = cls_loss + weight * loss_grl                                          #loss进行更新，加上域自适应的loss
        #loss = cls_loss + weight * loss_grl + 0.3 * pseudo_loss



        #sampled_source, sampled_target = sample_tensors(encoded_source, encoded_target)
        # 再计算loss
        #loss_mmd = mmd_loss(sampled_source, sampled_target)
        #loss = cls_loss + 0.1 * loss_mmd




        '''
        if epoch < 100:
            loss = cls_loss + weight * loss_grl 
        if epoch >= 100:
            loss = cls_loss + (weight+1) * loss_grl 
        '''
        '''
        # use target classifier loss:
        target_logits = cls_model(encoded_target)                               #直接使用分类模型
        target_probs = F.softmax(target_logits, dim=-1)                             #eX的softmax
        target_probs = torch.clamp(target_probs, min=1e-9, max=1.0)                     #裁剪target_probs，设立最小值，不完全为0

        loss_entropy = torch.mean(torch.sum(-target_probs * torch.log(target_probs), dim=-1))  #就是交叉熵函数，用来让模型输出更自信的

        loss = loss + loss_entropy* (epoch / epochs * 0.01)             #加上预测模型输出的loss，越到后面应该放大模型输出自信loss
        
        '''
        print("epoch:{}, loss: {}".format(epoch,loss))     
        

    else:
        loss = cls_loss
        print("loss: {}".format(loss)) 

    
    optimizer.zero_grad()                                       #清除梯度，重新计算梯度
    loss.backward()                                                 #计算损失函数的梯度
    optimizer.step()                                        #更新模型参数

    return loss
    
    '''
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    source_correct , source_macro_f1= test(source_data, "source", source_data.test_mask)
    scheduler.step(source_macro_f1)
    '''


best_source_acc = 0.0
best_target_acc = 0.0
best_sorce_F1 = 0.0
best_target_F1 = 0.0
best_epoch = 0.0
best_path_len = path_len
best_lr = lr


embedding_train_best = None
embedding_test_best = None                                 
pre_train_best = None
pre_test_best = None 

min_loss = 1e10
patience_cnt = 0

for epoch in range(1, epochs):                 
    loss = train(epoch)
    #source_correct , source_macro_f1= test(source_data, "source", source_data.test_mask)
    source_correct , source_macro_f1= test(source_data, "source")
    target_correct , target_macro_f1= test(target_data, "target")
    #print
    print("source_acc: {}, target_acc: {} ,source_marco_F1: {} ,target_marco_F1: {}".format(source_correct, target_correct, source_macro_f1, target_macro_f1))
    #if target_correct > best_target_acc:
    
    if target_macro_f1 > best_target_F1:
        best_target_acc = target_correct
        best_source_acc = source_correct
        best_target_F1 = target_macro_f1
        best_source_F1 = source_macro_f1
        best_epoch = epoch
        embedding_train_best = embedding_train
        #print(embedding_train_best.shape)
        #print(type(embedding_train_best))
        embedding_test_best = embedding_test
        #print(embedding_test_best.shape)
        #print(type(embedding_test_best))
        pre_train_best = pre_source
        pre_test_best = pre_test
        #print(pre_train_best.shape)
        #print(pre_test_best.shape)
    
    '''
    if loss < min_loss:
        min_loss = loss
        best_epoch = epoch
        patience_cnt = 0
        best_target_acc = target_correct
        best_source_acc = source_correct
        best_target_F1 = target_macro_f1
        best_source_F1 = source_macro_f1
        best_epoch = epoch
        embedding_train_best = embedding_train
        #print(embedding_train_best.shape)
        #print(type(embedding_train_best))
        embedding_test_best = embedding_test
        #print(embedding_test_best.shape)
        #print(type(embedding_test_best))
        pre_train_best = pre_source
        pre_test_best = pre_test
        #print("patience_cnt")
        #print(patience_cnt)
        #print(min_loss)

    else:
        patience_cnt = patience_cnt + 1
        #print(patience_cnt)

    if patience_cnt == patience:
        break
    '''
    '''
    if epoch == epoch_end:
        best_target_acc = target_correct
        best_source_acc = source_correct
        best_target_F1 = target_macro_f1
        best_source_F1 = source_macro_f1
        best_epoch = epoch
        embedding_train_best = embedding_train
        #print(embedding_train_best.shape)
        #print(type(embedding_train_best))
        embedding_test_best = embedding_test
        #print(embedding_test_best.shape)
        #print(type(embedding_test_best))
        pre_train_best = pre_source
        pre_test_best = pre_test
        #print(pre_train_best.shape)
        #print(pre_test_best.shape)
        break
    '''    

    
       
#测试参数使用

#for path_len in [3]:
    #for lr in [1e-3,2e-3,3e-3,4e-3,5e-3,6e-3,7e-3,8e-3,9e-3,1e-2]:
'''encoder = GNN(type="gcn").to(device)                        #上一个gcn
        if use_UDAGCN:                                                  #下面一个gcn
            ppmi_encoder = GNN(base_model=encoder, type="ppmi", path_len = path_len).to(device)
        
        cls_model = nn.Sequential(
        nn.Linear(encoder_dim, dataset.num_classes),                    #把16转化成分类的维数
        ).to(device)
        
        domain_model = nn.Sequential(                                           #域分类的模型
        GRL(),                                                  #只是定义了还没传数据使用
        nn.Linear(encoder_dim, 40), 
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(40, 2),
        ).to(device)
        
        att_model = Attention(encoder_dim).cuda()
        models = [encoder, cls_model, domain_model]                                         #普通的gcn三个模型
        if use_UDAGCN:                                                              #如果使用use_UDAGCN的话model需要扩充两个模型
            models.extend([ppmi_encoder, att_model])'''
        #params = itertools.chain(*[model.parameters() for model in models])                     #把模型中的各个参数展平，估计是一起训练                
        #optimizer = torch.optim.Adam(params, lr = lr)                                   #使用 Adam 优化器，学习率为 0.003
'''for model in models:
            model.reset_parameters()
    for epoch in range(1, epochs):                  
        train(epoch)
        source_correct , source_macro_f1= test(source_data, "source", source_data.test_mask)
        target_correct , target_macro_f1= test(target_data, "target")
        print
        print("source_acc: {}, target_acc: {} ,source_marco_F1: {} ,target_marco_F1: {}".format(source_correct, target_correct, source_macro_f1, target_macro_f1))
        #if target_correct > best_target_acc:
        if target_macro_f1 > best_target_F1:
                best_target_acc = target_correct
                best_source_acc = source_correct
                best_target_F1 = target_macro_f1
                best_source_F1 = source_macro_f1
                best_epoch = epoch
                best_lr = lr
                best_path_len = path_len'''

                    
        
print("=============================================================")
line = "{} - Epoch: {} , path_len:{}, lr:{}, \nbest_source_acc: {}, best_target_acc: {} , best_source_marco_F1: {}, best_target_marco_F1: {}\n"\
    .format(id, best_epoch, best_path_len, best_lr, best_source_acc, best_target_acc,best_source_F1,best_target_F1)
#with open("/home/guansheng/code/UDAGCN-master copy/out/Mo.txt", "a", encoding="utf-8") as file:
    # 将字符串写入文件
#    file.write(line)



'''
adata = sc.read_h5ad(batch_embedding_path)
batch = adata.obs['Batch'].to_numpy()
#print(batch.shape)
#print(type(batch))

with open(dictory_idx, 'rb') as f:
    loaded_mapping = pickle.load(f)
index_to_label = {v: k for k, v in loaded_mapping.items()}

#embedding
combined_tensor_embedding = torch.cat([embedding_train_best, embedding_test_best], dim=0)
combined_array_embedding = combined_tensor_embedding.cpu().detach().numpy()

#label
combined_tensor_label = torch.cat([source_data.y, target_data.y], dim=0)
combined_array_label = combined_tensor_label.cpu().numpy()
numpy_labels_label = np.array([index_to_label[int(i)] for i in combined_array_label])
#print(numpy_labels_label.shape)

#pre
combined_tensor_pre = torch.cat([pre_train_best, pre_test_best], dim=0)
combined_array_pre = combined_tensor_pre.cpu().numpy()
numpy_labels_pre = np.array([index_to_label[int(i)] for i in combined_array_pre])
#print(numpy_labels_pre.shape)

adata_embedding = AnnData(combined_array_embedding)
adata_embedding.obs['CellType'] = numpy_labels_label
adata_embedding.obs['Batch'] = batch
adata_embedding.obs['Pred'] = numpy_labels_pre

print(adata_embedding)
adata_embedding.write(embedding_path)

'''


#反向数据






print(line)



