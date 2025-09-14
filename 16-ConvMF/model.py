import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torch.optim as optim

import gensim
from tqdm import tqdm


class ConvMF(nn.Module):
    '''
    KDD 2019 DAML
    '''
    def __init__(self, config):
        super(ConvMF, self).__init__()
        self.config = config
        #------------------------Item CNN------------------------------
        self.CNN = CNN(config)
        #------------------------PMF-------------------------
        self.PMF = PMF(config)
        # self.PMF = self.PMF.cuda(device=config.device_id)
        # model_state_dict = torch.load(f"./Models/PMF/PMF-{config.file_name}.pt")
        # self.PMF.load_state_dict(model_state_dict)
    
    def forward(self, item_doc, overall, uid, iid):
        # 先训练PMF参数
        V = self.CNN(item_doc)
        loss = self.PMF(overall, uid, iid, V)
        return loss
    
    def predict(self, datas):
        user_doc, item_doc, user_masks, item_masks, overall, uid, iid = datas
        uid, iid = uid.cuda(device=self.config.device_id), iid.cuda(device=self.config.device_id)
        overall = overall.cuda(device=self.config.device_id)
        item_doc = item_doc.cuda(device=self.config.device_id)

        #其次训练CNN参数
        V = self.CNN(item_doc)
        score = self.PMF.predict(uid, iid, V)
        return score


class CNN(nn.Module):
    def __init__(self, config):
        super(CNN, self).__init__()
        self.config = config
        # ---------------------------Embedding------------------------------
        w2v = self.config.glove_w2v
        print(w2v.vectors.shape)
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.word_embedding = nn.Embedding.from_pretrained(w2v_vectors)
                                            
        self.conv1 = nn.Sequential(
            # 卷积层的激活函数
            # 将embedding dimension看做channels数
            nn.Conv1d(config.word_dim, config.num_filters, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=config.max_len - 3 + 1)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(config.word_dim, config.num_filters, kernel_size=4),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=config.max_len - 4 + 1)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(config.word_dim, config.num_filters, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=config.max_len - 5 + 1)
        )

        '''Dropout Layer'''
        self.layer = nn.Linear(config.num_filters*3, config.dim)
        self.dropout = nn.Dropout(config.drop_out)

        '''Projection Layer & Output Layer'''
        self.output_layer = nn.Linear(config.dim, config.pmf_dim)

    def forward(self, inputs):
        size = len(inputs)
        embeds = self.word_embedding(inputs)

        # 进入卷积层前需要将Tensor第二个维度变成emb_dim，作为卷积的通道数
        embeds = embeds.view([len(embeds), self.config.word_dim, -1])
        # concatenate the tensors
        x = self.conv1(embeds)
        y = self.conv2(embeds) 
        z = self.conv3(embeds)
        flatten = torch.cat((x.view(size, -1), y.view(size, -1), z.view(size, -1)), 1)

        out = F.tanh(self.layer(flatten))
        out = self.dropout(out)
        out = F.tanh(self.output_layer(out))

        return out


class PMF(torch.nn.Module):
    def __init__(self, config, lam_u=0.3, lam_v=0.3):
        super().__init__()
        self.config = config

        self.U = nn.Parameter(torch.randn(size=(config.user_num, config.pmf_dim)))
        self.V = nn.Parameter(torch.randn(size=(config.item_num, config.pmf_dim)))

        self.lam_u = lam_u
        self.lam_v = lam_v

        self.bias_u = nn.Parameter(torch.randn(size=(config.user_num, 1)))
        self.bias_i = nn.Parameter(torch.randn(size=(config.item_num, 1)))
        self.alpha = nn.Parameter(torch.randn(size=(1, 1)))
    
    def forward(self, overall, uid, iid, CNN_V):
        U_i = self.U[uid]
        ori_V_i = self.V[iid]
        V_i = CNN_V

        pre_r = torch.diag(U_i @ V_i.t()).unsqueeze(1)
        Loss = overall * (overall - pre_r) ** 2
        u_reg = self.lam_u * torch.norm(U_i, p=1, dim=1) ** 2
        v_reg = self.lam_v * torch.norm(ori_V_i-CNN_V, p=1, dim=1) ** 2
        return Loss + u_reg.unsqueeze(1) + v_reg.unsqueeze(1)
    
    def predict(self, uid, iid, CNN_V):
        U_i = self.U[uid]
        detach_U_i = U_i.detach()
        V_i = CNN_V

        pred = torch.diag(detach_U_i @ V_i.t()).unsqueeze(1)
        return pred