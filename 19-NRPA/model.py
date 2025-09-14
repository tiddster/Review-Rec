import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim

class NRPA(nn.Module):
    def __init__(self, config):
        # :param review_size: review句子的数量
        # :param word_vec_dim: 词向量维度
        # :param conv_length: 卷积核的长度
        # :param conv_kernel_num: 卷积核数量
        # :param word_weights: 词向量矩阵权重
        # :param u_id_matrix_len: user_id总个数
        # :param i_id_matrix_len: item_id总个数
        # :param id_embedding_dim: id向量维度
        # :param atten_vec_dim: attention向量的维度
        super(NRPA, self).__init__()
        self.config = config
        self.review_size = config.max_len

        w2v = gensim.models.Word2Vec.load(config.w2v_path)
        w2v_vectors = torch.from_numpy(w2v.wv.vectors).cuda(device=config.device_id)
        #self.embedding_review.weight.data.copy_(w2v_vectors)
        self.user_reveiw_net = ReviewEncoder(
            word_vec_dim=config.word_dim, 
            conv_length=config.kernel_size, 
            conv_kernel_num=config.filters_nums, 
            word_weights=w2v_vectors,
            id_matrix_len=config.user_num, 
            id_embedding_dim=config.id_embedding_dim, 
            atten_vec_dim=config.atten_vec_dim
        )
        self.item_review_net = ReviewEncoder(
            word_vec_dim=config.word_dim, 
            conv_length=config.kernel_size, 
            conv_kernel_num=config.filters_nums, 
            word_weights=w2v_vectors,
            id_matrix_len=config.item_num, 
            id_embedding_dim=config.id_embedding_dim, 
            atten_vec_dim=config.atten_vec_dim
        )

        self.user_net = UIEncoder(
            conv_kernel_num=config.filters_nums, 
            id_matrix_len=config.user_num,
            id_embedding_dim=config.id_embedding_dim, 
            atten_vec_dim=config.atten_vec_dim
        )
        self.item_net = UIEncoder(
            conv_kernel_num=config.filters_nums, 
            id_matrix_len=config.item_num, 
            id_embedding_dim=config.id_embedding_dim, 
            atten_vec_dim=config.atten_vec_dim
        )

        self.fm = FM(config.filters_nums * 2, config.fm_k)

    def forward(self, datas):
        # u_text (u_batch, review_size, review_length)
        # i_text (i_batch, review_size, review_length)
        user_doc, item_doc, user_masks, item_masks, _, uid, iid = datas
        user_doc, item_doc, user_masks, item_masks \
            = user_doc.cuda(device=self.config.device_id), item_doc.cuda(device=self.config.device_id),\
            user_masks.cuda(device=self.config.device_id), item_masks.cuda(device=self.config.device_id)
        uid, iid = uid.cuda(device=self.config.device_id), iid.cuda(device=self.config.device_id)

        batch_size      = uid.shape[0]
        new_batch       = batch_size * self.review_size
        user_doc        = user_doc.reshape(new_batch, -1)
        mul_u_ids       = uid.unsqueeze(1)
        mul_u_ids       = torch.cat((mul_u_ids,) * self.review_size,dim=1).reshape(-1)
        d_matrix_user   = self.user_reveiw_net(user_doc, mul_u_ids)
        d_matrix_user   = d_matrix_user.reshape(batch_size, self.review_size, -1).permute(0,2,1)

        item_doc        = item_doc.reshape(new_batch, -1)
        mul_i_ids       = iid.unsqueeze(1)
        mul_i_ids       = torch.cat((mul_i_ids,) * self.review_size,dim=1).reshape(-1)
        d_matrix_item   = self.item_review_net(item_doc, mul_i_ids)
        d_matrix_item   = d_matrix_item.reshape(batch_size, self.review_size, -1).permute(0,2,1)

        pu = self.user_net(d_matrix_user, uid).squeeze(2)
        qi = self.item_net(d_matrix_item, iid).squeeze(2)

        x = torch.cat((pu, qi), dim=1)
        rate = self.fm(x)
        return rate

class ReviewEncoder(nn.Module):
    def __init__(self, word_vec_dim, conv_length, conv_kernel_num, word_weights,
                 id_matrix_len, id_embedding_dim, atten_vec_dim):
        # :param word_vec_dim: 词向量维度
        # :param conv_length: 卷积核的长度
        # :param conv_kernel_num: 卷积核数量
        # :param word_weights: 词向量矩阵权重
        # :param id_matrix_len: id总个数
        # :param id_embedding_dim: id向量维度
        # :param atten_vec_dim: attention向量的维度
        super(ReviewEncoder, self).__init__()
        self.embedding_review = nn.Embedding.from_pretrained(word_weights)

        self.embedding_id     = nn.Embedding(id_matrix_len, id_embedding_dim)
        self.conv = nn.Conv1d( # input shape (batch_size, review_length, word_vec_dim)
            in_channels = word_vec_dim,
            out_channels = conv_kernel_num, 
            kernel_size = conv_length,
            padding = (conv_length -1) //2
        )# output shape (batch_size, conv_kernel_num, review_length)
        self.drop = nn.Dropout(0.5)
        self.l1 = nn.Linear(id_embedding_dim, atten_vec_dim)
        self.A1 = nn.Parameter(torch.randn(atten_vec_dim, conv_kernel_num), requires_grad=True)

    def forward(self, review, ids):
        # now the batch_size = user_batch * review_size
        review_vec      = self.embedding_review(review) #(batch_size, review_length, word_vec_dim)
        review_vec      = review_vec.permute(0, 2, 1)
        c               = F.relu(self.conv(review_vec)) #(batch_size, conv_kernel_num, review_length)
        c               = self.drop(c)
        id_vec          = self.embedding_id(ids) #(batch_size, id_embedding_dim)
        qw              = F.relu(self.l1(id_vec)) #(batch_size, atten_vec_dim)
        g               = torch.mm(qw, self.A1).unsqueeze(1) #(batch_size, 1, conv_kernel_num)
        g               = torch.bmm(g, c) #(batch_size, 1, review_length)
        alph            = F.softmax(g, dim=2) #(batch_size, 1, review_length)
        d               = torch.bmm(c, alph.permute(0, 2, 1)) #(batch_size, conv_kernel_num, 1)
        return d


class UIEncoder(nn.Module):
    def __init__(self, conv_kernel_num, id_matrix_len, id_embedding_dim, atten_vec_dim):

        # :param conv_kernel_num: 卷积核数量
        # :param id_matrix_len: id总个数
        # :param id_embedding_dim: id向量维度
        # :param atten_vec_dim: attention向量的维度
        super(UIEncoder, self).__init__()
        self.embedding_id = nn.Embedding(id_matrix_len, id_embedding_dim)
        self.review_f = conv_kernel_num
        self.l1 = nn.Linear(id_embedding_dim, atten_vec_dim)
        self.A1 = nn.Parameter(torch.randn(atten_vec_dim, conv_kernel_num), requires_grad=True)

    def forward(self, word_Att, ids):
        # now the batch_size = user_batch
        # word_Att => #(batch_size, conv_kernel_num, review_size)
        id_vec          = self.embedding_id(ids) #(batch_size, id_embedding_dim)
        qr              = F.relu(self.l1(id_vec)) #(batch_size, atten_vec_dim)
        e               = torch.mm(qr, self.A1).unsqueeze(1) #(batch_size, 1, conv_kernel_num)
        e               = torch.bmm(e, word_Att) #(batch_size, 1, review_size)
        beta            = F.softmax(e, dim=2) #(batch_size, 1, review_size)
        q               = torch.bmm(word_Att, beta.permute(0, 2, 1)) #(batch_size, conv_kernel_num, 1)
        return q
                                                    

class FM(nn.Module):

    def __init__(self, dim, fm_k):
        super(FM, self).__init__()
        # ---------------------------fc_linear------------------------------
        self.fc = nn.Linear(dim, 1)
        # ------------------------------FM----------------------------------
        self.fm_V = nn.Parameter(torch.randn(dim, fm_k))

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
                                            






