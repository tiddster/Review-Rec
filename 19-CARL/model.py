import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim


class CARL(nn.Module):
    '''
    2019 CARL
    '''
    def __init__(self, config):
        super(CARL, self).__init__()
        self.config = config
        #---------------------------Embedding------------------------------
        self.user_word_embs = nn.Embedding(config.vocab_size, config.word_dim)  # vocab_size * 100
        self.item_word_embs = nn.Embedding(config.vocab_size, config.word_dim)  # vocab_size * 100

        self.uid_embs = nn.Embedding(config.user_num, config.n_latent)
        self.iid_embs = nn.Embedding(config.item_num, config.n_latent)
        # ------------------------Convolution Layer--------------------------------
        self.aux_M = nn.Parameter(torch.randn(config.num_filters, config.num_filters))

        self.user_conv1 = nn.Conv2d(1, config.num_filters, (3, config.word_dim))
        self.user_conv2 = nn.Conv2d(1, config.num_filters, (3, config.num_filters))
        self.item_conv1 = nn.Conv2d(1, config.num_filters, (3, config.word_dim))
        self.item_conv2 = nn.Conv2d(1, config.num_filters, (3, config.num_filters))

        self.fc_u = nn.Sequential(
            nn.Linear(config.num_filters, config.n_latent),
            nn.ReLU()
        )
        self.fc_i = nn.Sequential(
            nn.Linear(config.num_filters, config.n_latent),
            nn.ReLU()
        )

        #-------------------------FM bias-------------------------------
        self.FM_id = FM(config)
        self.FM_mlp = FM(config)
        self.b_users = nn.Parameter(torch.randn(config.user_num, 1))
        self.b_items = nn.Parameter(torch.randn(config.item_num, 1))

        self.init_param()

    def init_param(self):
        cnns = [self.user_conv1, self.user_conv2, self.item_conv1, self.item_conv2]
        for cnn in cnns:
            nn.init.xavier_normal_(cnn.weight)
            nn.init.uniform_(cnn.bias, -0.1, 0.1)
        
        for name, param in self.fc_u.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
        
        for name, param in self.fc_i.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)

        nn.init.uniform_(self.uid_embs.weight, a=-0.1, b=0.1)
        nn.init.uniform_(self.iid_embs.weight, a=-0.1, b=0.1)

        # w2v = gensim.models.Word2Vec.load(self.config.w2v_path)
        # w2v_vectors = torch.from_numpy(w2v.wv.vectors).cuda(device=self.config.device_id)
        # self.user_word_embs.weight.data.copy_(w2v_vectors)
        # self.item_word_embs.weight.data.copy_(w2v_vectors)

        nn.init.uniform_(self.b_users, a=0.5, b=1.5)
        nn.init.uniform_(self.b_items, a=0.5, b=1.5)
    
    def forward(self, user_doc, item_doc, uid, iid):
        #---------------------Embedding-----------------------
        # [b, 1, len, dim]
        u_doc_emb = self.user_word_embs(user_doc).unsqueeze(1)
        i_doc_emb = self.item_word_embs(item_doc).unsqueeze(1)
        #---------------attention cnn interaction---------------
        #[b, flt]
        user_conv, item_conv = self.attentional_avg_pooling(u_doc_emb, i_doc_emb)
        #[b, lat]
        user_mlp = self.fc_u(user_conv)
        item_mlp = self.fc_i(item_conv)

        #--------------------FM-------------------------
        #[b, lat*3]
        mlp_feature = torch.concat([user_mlp*item_mlp, user_mlp, item_mlp], dim=1)
        #[b, lat*3]
        uid_emb = self.uid_embs(uid)
        iid_emb = self.iid_embs(iid)
        id_feature = torch.concat([uid_emb*iid_emb, uid_emb, iid_emb], dim=1)

        FM_mlp = self.FM_mlp(mlp_feature)
        FM_id = self.FM_id(id_feature)
        alpha = FM_mlp/(FM_mlp+FM_id)  #两个FM加权和
        score = alpha * FM_mlp + (1-alpha) * FM_id
        return score + self.b_users[uid] + self.b_items[iid]

    
    def attentional_avg_pooling(self, u_doc_emb, i_doc_emb):
        #[b, 1, flt, len]
        user_conv1 = F.relu(self.user_conv1(u_doc_emb))
        item_conv1 = F.relu(self.item_conv1(i_doc_emb))
        #[b, ulen, flt]
        user_conv1 = user_conv1.squeeze(3).transpose(1,2)
        #[b, flt, ilen]
        item_conv1 = item_conv1.squeeze(3)

        #--------------attentional layer-----------------
        #[b, ulen, flt] @ [b, flt, flt] @ [b, flt, ilen] = [b, ulen, ilen]
        ui_score = F.tanh((user_conv1 @ self.aux_M) @ item_conv1)
        #[b, ulen, ilen] -> [b, ulen]
        pool_u = F.avg_pool1d(ui_score, ui_score.size(2))
        att_weight_u = F.softmax(pool_u, dim=1)
        #[b, ilen, ulen] -> [b, ilen]
        pool_i = F.avg_pool1d(ui_score.transpose(1,2), ui_score.size(2))
        att_weight_i = F.softmax(pool_i, dim=1)
        #[b, len, flt]
        hu = user_conv1 * att_weight_u
        hi = item_conv1.transpose(1,2) * att_weight_i
        # -----------------abs cnn-------------------------
        #[b, flt, len]
        user_conv2 = F.relu(self.user_conv2(hu.unsqueeze(1))).squeeze(-1)
        item_conv2 = F.relu(self.item_conv2(hi.unsqueeze(1))).squeeze(-1)
        #[b, flt]
        user_conv2 = F.avg_pool1d(user_conv2, user_conv2.size(-1)).squeeze(-1)
        item_conv2 = F.avg_pool1d(item_conv2, item_conv2.size(-1)).squeeze(-1)

        return user_conv2, item_conv2
                                                    

class FM(nn.Module):

    def __init__(self, config):
        super(FM, self).__init__()
        dim = config.n_latent * 3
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
                                            






