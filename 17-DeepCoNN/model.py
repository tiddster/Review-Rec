import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim


class DeepCoNN(nn.Module):
    '''
    deep conn 2017
    '''
    def __init__(self, config):
        super(DeepCoNN, self).__init__()
        self.config = config
        self.num_fea = 1 # DOC

        w2v = self.config.w2v
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.user_word_embs = nn.Embedding.from_pretrained(w2v_vectors)
        self.item_word_embs = nn.Embedding.from_pretrained(w2v_vectors)

        self.user_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.word_dim))
        self.item_cnn = nn.Conv2d(1, config.filters_num, (config.kernel_size, config.word_dim))

        self.user_fc_linear = nn.Linear(config.filters_num, config.fc_dim)
        self.item_fc_linear = nn.Linear(config.filters_num, config.fc_dim)
        self.dropout = nn.Dropout(self.config.drop_out)

        self.FM = FM(config)

    def forward(self, user_doc, item_doc):
        b, _ = user_doc.shape
        #[b, len, dim]
        user_doc = self.user_word_embs(user_doc)
        item_doc = self.item_word_embs(item_doc)

        #[b, fn, len]
        u_fea = F.relu(self.user_cnn(user_doc.unsqueeze(1))).squeeze(3)
        i_fea = F.relu(self.item_cnn(item_doc.unsqueeze(1))).squeeze(3)
        #[b, fn]
        u_fea = F.max_pool1d(u_fea, u_fea.size(2)).squeeze(2)
        i_fea = F.max_pool1d(i_fea, i_fea.size(2)).squeeze(2)
        u_fea = self.dropout(self.user_fc_linear(u_fea))
        i_fea = self.dropout(self.item_fc_linear(i_fea))

        u_fea, i_fea = u_fea.reshape(b,-1), i_fea.reshape(b,-1)
        cat_feature = torch.concat([u_fea, i_fea], dim=1)

        score = self.FM(cat_feature)

        return score

class FM(nn.Module):

    def __init__(self, config):
        super(FM, self).__init__()
        dim = config.fc_dim * 2
        # ---------------------------fc_linear------------------------------
        self.fc = nn.Linear(dim, 1)
        # ------------------------------FM----------------------------------
        self.fm_V = nn.Parameter(torch.randn(dim, config.dim_V))

        self.init_weight()

    def init_weight(self):
        nn.init.uniform_(self.fc.weight, -0.05, 0.05)
        nn.init.constant_(self.fc.bias, 0.0)
        nn.init.uniform_(self.fm_V, -0.05, 0.05)

    def build_fm(self, input_vec):
        '''
        y = w_0 + \sum {w_ix_i} + \sum_{i=1}\sum_{j=i+1}<v_i, v_j>x_ix_j
        factorization machine layer
        refer: https://github.com/vanzytay/KDD2018_MPCN/blob/master/tylib/lib
                      /compose_op.py#L13
        '''
        # linear part: first two items
        fm_linear_part = self.fc(input_vec)

        fm_interactions_1 = (input_vec @ self.fm_V) ** 2
        fm_interactions_2 = input_vec ** 2 @ self.fm_V ** 2

        fm_output = 0.5 * torch.sum(fm_interactions_1 - fm_interactions_2, 1, keepdim=True) + fm_linear_part
        return fm_output

    def forward(self, feature):
        fm_out = self.build_fm(feature)
        return fm_out