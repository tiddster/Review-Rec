# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim


class NARRE(nn.Module):
    '''
    NARRE: WWW 2018
    '''
    def __init__(self, opt):
        super(NARRE, self).__init__()
        self.config = opt

        self.user_net = Net(opt, 'user')
        self.item_net = Net(opt, 'item')

        self.lfm = LFM(opt)

    def forward(self, user_reviews, item_reviews, uid, iid):
        u_fea = self.user_net(user_reviews, uid)
        i_fea = self.item_net(item_reviews, iid)
        cat_feature = torch.cat([u_fea, i_fea], dim=1)
        score = self.lfm(cat_feature, uid, iid)
        return score


class Net(nn.Module):
    def __init__(self, config, uori='user'):
        super(Net, self).__init__()
        self.config = config

        if uori == 'user':
            id_num = self.config.user_num
        else:
            id_num = self.config.item_num

        w2v = self.config.w2v
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.id_embedding = nn.Embedding(id_num, self.config.n_latent)  # user/item num * 32
        self.word_embs = nn.Embedding.from_pretrained(w2v_vectors).requires_grad_(False)
        self.review_linear = nn.Linear(self.config.filters_num, self.config.n_latent)
        self.id_linear = nn.Linear(self.config.n_latent, self.config.n_latent, bias=False)
        self.attention_linear = nn.Linear(self.config.n_latent, 1)
        self.fc_layer = nn.Linear(self.config.filters_num, self.config.n_latent)

        self.cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.word_dim))

        self.dropout = nn.Dropout(self.config.drop_out)
        self.init_param()

    def forward(self, reviews, ids):
        # --------------- word embedding ----------------------------------
        reviews = self.word_embs(reviews).detach()  # size * 300
        bs, r_num, r_len, wd = reviews.size()
        reviews = reviews.view(-1, r_len, wd)
        #[b, 32]
        id_emb = self.id_embedding(ids)

        # --------cnn for review--------------------
        fea = F.relu(self.cnn(reviews.unsqueeze(1))).squeeze(3)  # .permute(0, 2, 1)
        fea = F.max_pool1d(fea, fea.size(2)).squeeze(2)
        fea = fea.view(-1, r_num, fea.size(1))

        # ------------------linear attention-------------------------------
        rs_mix = F.relu(self.review_linear(fea))
        att_score = self.attention_linear(rs_mix)
        att_weight = F.softmax(att_score, 1)
        r_fea = fea * att_weight
        r_fea = r_fea.sum(1)
        r_fea = self.dropout(r_fea)
        out = id_emb + self.fc_layer(r_fea)

        return out

    def init_param(self):
        nn.init.xavier_normal_(self.cnn.weight)
        nn.init.constant_(self.cnn.bias, 0.1)

        nn.init.uniform_(self.id_linear.weight, -0.1, 0.1)

        nn.init.uniform_(self.review_linear.weight, -0.1, 0.1)
        nn.init.constant_(self.review_linear.bias, 0.1)

        nn.init.uniform_(self.attention_linear.weight, -0.1, 0.1)
        nn.init.constant_(self.attention_linear.bias, 0.1)

        nn.init.uniform_(self.fc_layer.weight, -0.1, 0.1)
        nn.init.constant_(self.fc_layer.bias, 0.1)

        nn.init.uniform_(self.id_embedding.weight, a=-0.1, b=0.1)

import torch
import torch.nn as nn
import torch.nn.functional as F

class LFM(nn.Module):

    def __init__(self, config):
        super(LFM, self).__init__()
        dim = config.n_latent

        # ---------------------------fc_linear------------------------------
        self.fc = nn.Linear(dim, 1)
        # -------------------------LFM-user/item-bias-----------------------
        self.b_users = nn.Parameter(torch.randn(config.user_num, 1))
        self.b_items = nn.Parameter(torch.randn(config.item_num, 1))
        self.b_glo = nn.Parameter(torch.randn(1))

        self.init_weight()

    def init_weight(self):
        nn.init.uniform_(self.fc.weight, a=-0.1, b=0.1)
        nn.init.uniform_(self.fc.bias, a=0.5, b=1.5)
        nn.init.uniform_(self.b_users, a=0.5, b=1.5)
        nn.init.uniform_(self.b_items, a=0.5, b=1.5)
        nn.init.uniform_(self.b_glo, a=-0.5, b=0.5)

    def rescale_sigmoid(self, score, a, b):
        return a + torch.sigmoid(score) * (b - a)

    def forward(self, feature, user_id, item_id):
        u_f, i_f = torch.split(feature, feature.size(1) // 2, dim=1)
        final_fea = u_f * i_f
        return self.fc(final_fea) + self.b_users[user_id] + self.b_items[item_id] + self.b_glo
