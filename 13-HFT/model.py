import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from gensim.models import ldamodel


class HFT(nn.Module):
    '''
    2013 HFT
    '''
    def __init__(self, config):
        super(HFT, self).__init__()
        #-----------------PMF------------------------
        self.U = nn.Parameter(torch.randn(size=(config.user_num, config.K)))
        self.V = nn.Parameter(torch.randn(size=(config.item_num, config.K)))

        self.bias_u = nn.Parameter(torch.randn(size=(config.user_num, 1)))
        self.bias_i = nn.Parameter(torch.randn(size=(config.item_num, 1)))
        self.alpha = nn.Parameter(torch.randn(size=(1, 1)))

        self.lam_u = config.lam_u
        self.lam_v = config.lam_v
        #-----------------HFT------------------------
        self.bias_w = nn.Parameter(torch.randn(size=(config.vocab_size, 1)))
        self.lam_t = config.lam_t
    
    def forward(self, topic_word_id, topic_word_dis, topic_dis, overall, uid, iid):
        """
        topic_word:[b, num, len]
        topic_word_probs: [b, num, len]
        topic_probs:[b, num]
        """
        U_i = self.U[uid]
        V_i = self.V[iid]
        #-----------------rating loss-----------------------        
        pred = self.alpha + self.bias_i[iid] + self.bias_u[uid] + torch.sum(U_i * V_i, dim=1, keepdim=True)
        pred_loss = overall * (pred - overall) ** 2

        u_reg = self.lam_u * torch.norm(U_i, p=1, dim=1) ** 2
        v_reg = self.lam_v * torch.norm(V_i, p=1, dim=1) ** 2
        #-----------------corpus likelihood------------------
        #[b, num, len]
        word_latent = topic_word_dis + self.bias_w[topic_word_id].squeeze(-1)
        e_phi = torch.exp(word_latent)
        #[b, num, 1]
        word_z = torch.sum(e_phi, dim=-1).unsqueeze(2)
        corpus_likelihood = torch.sum(
            (word_latent - torch.log(word_z)) * topic_word_dis, dim=-1
        )*topic_dis

        return pred_loss + u_reg.unsqueeze(1) + v_reg.unsqueeze(1) - self.lam_t * torch.sum(corpus_likelihood,dim=-1,keepdim=True)

    def predict(self, uid, iid):
        U_i = self.U[uid]
        V_i = self.V[iid]

        pred = torch.sum(U_i * V_i, dim=1).unsqueeze(1)
        return pred + self.bias_u[uid] + self.bias_i[iid] + self.alpha




