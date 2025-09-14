# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim


class DAML(nn.Module):
    '''
    KDD 2019 DAML
    '''
    def __init__(self, config):
        super(DAML, self).__init__()

        self.config = config
        self.num_fea = 2  # ID + DOC
        self.user_word_embs = nn.Embedding(config.vocab_size, config.word_dim).requires_grad_(False)  # vocab_size * 100
        self.item_word_embs = nn.Embedding(config.vocab_size, config.word_dim).requires_grad_(False)  # vocab_size * 100

        # share
        self.word_cnn = nn.Conv2d(1, 1, (5, config.word_dim), padding=(2, 0))
        # document-level cnn
        self.user_doc_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.word_dim), padding=(1, 0))
        self.item_doc_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.word_dim), padding=(1, 0))
        # abstract-level cnn
        self.user_abs_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.filters_num))
        self.item_abs_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.filters_num))

        self.unfold = nn.Unfold((3, config.filters_num), padding=(1, 0))

        # fc layer
        self.user_fc = nn.Linear(config.filters_num, config.n_latent)
        self.item_fc = nn.Linear(config.filters_num, config.n_latent)

        self.uid_embedding = nn.Embedding(config.user_num + 2, config.n_latent)
        self.iid_embedding = nn.Embedding(config.item_num + 2, config.n_latent)

        #MLP
        self.MLP = MLP(config)

        self.init_param()

    def forward(self, user_doc, item_doc, uid, iid):
        '''
        user_reviews, item_reviews, uids, iids, \
        user_item2id, item_user2id, user_doc, item_doc = datas
        '''
        # ------------------ review encoder ---------------------------------
        user_word_embs = self.user_word_embs(user_doc)
        item_word_embs = self.item_word_embs(item_doc)
        # (BS, 100, DOC_LEN, 1)
        user_local_fea = self.local_attention_cnn(user_word_embs, self.user_doc_cnn)
        item_local_fea = self.local_attention_cnn(item_word_embs, self.item_doc_cnn)

        # DOC_LEN * DOC_LEN
        euclidean = (user_local_fea - item_local_fea.permute(0, 1, 3, 2)).pow(2).sum(1).sqrt()
        attention_matrix = 1.0 / (1 + euclidean)
        # (?, DOC_LEN)
        user_attention = attention_matrix.sum(2)
        item_attention = attention_matrix.sum(1)

        # (?, 32)
        user_doc_fea = self.local_pooling_cnn(user_local_fea, user_attention, self.user_abs_cnn, self.user_fc)
        item_doc_fea = self.local_pooling_cnn(item_local_fea, item_attention, self.item_abs_cnn, self.item_fc)

        # ------------------ id embedding ---------------------------------
        uid_emb = self.uid_embedding(uid)
        iid_emb = self.iid_embedding(iid)

        user_fea = torch.cat([user_doc_fea, uid_emb], 1)
        item_fea = torch.cat([item_doc_fea,  iid_emb], 1)

        cat_feature = torch.cat([user_fea, item_fea], dim=1)
        score = self.MLP(cat_feature)

        return score

    def local_attention_cnn(self, word_embs, doc_cnn):
        '''
        :Eq1 - Eq7
        '''
        local_att_words = self.word_cnn(word_embs.unsqueeze(1))
        local_word_weight = torch.sigmoid(local_att_words.squeeze(1))
        word_embs = word_embs * local_word_weight
        d_fea = doc_cnn(word_embs.unsqueeze(1))
        return d_fea

    def local_pooling_cnn(self, feature, attention, cnn, fc):
        '''
        :Eq11 - Eq13
        feature: (?, 100, DOC_LEN ,1)
        attention: (?, DOC_LEN)
        '''
        bs, n_filters, doc_len, _ = feature.shape
        feature = feature.permute(0, 3, 2, 1)  # bs * 1 * doc_len * embed
        attention = attention.reshape(bs, 1, doc_len, 1)  # bs * doc
        pools = feature * attention
        pools = self.unfold(pools)
        pools = pools.reshape(bs, 3, n_filters, doc_len)
        pools = pools.sum(dim=1, keepdims=True)  # bs * 1 * n_filters * doc_len
        pools = pools.transpose(2, 3)  # bs * 1 * doc_len * n_filters

        abs_fea = cnn(pools).squeeze(3)  # ? (DOC_LEN-2), 100
        abs_fea = F.avg_pool1d(abs_fea, abs_fea.size(2))  # ? 100
        abs_fea = F.relu(fc(abs_fea.squeeze(2)))  # ? 32

        return abs_fea

    def init_param(self):

        cnns = [self.word_cnn, self.user_doc_cnn, self.item_doc_cnn, self.user_abs_cnn, self.item_abs_cnn]
        for cnn in cnns:
            nn.init.xavier_normal_(cnn.weight)
            nn.init.uniform_(cnn.bias, -0.1, 0.1)

        fcs = [self.user_fc, self.item_fc]
        for fc in fcs:
            nn.init.uniform_(fc.weight, -0.1, 0.1)
            nn.init.constant_(fc.bias, 0.1)

        nn.init.uniform_(self.uid_embedding.weight, -0.1, 0.1)
        nn.init.uniform_(self.iid_embedding.weight, -0.1, 0.1)

        w2v = self.config.glove_w2v
        print(w2v.vectors.shape)
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.user_word_embs.weight.data.copy_(w2v_vectors)
        self.item_word_embs.weight.data.copy_(w2v_vectors)


class MLP(nn.Module):

    def __init__(self, config):
        super(MLP, self).__init__()
        dim = config.n_latent * 2
        # ---------------------------fc_linear------------------------------
        self.fc = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1)
        )

    def init_weight(self):
        nn.init.uniform_(self.fc.weight, 0.1, 0.1)
        nn.init.uniform_(self.fc.bias, a=0, b=0.2)

    def forward(self, feature):
        return self.fc(feature)
