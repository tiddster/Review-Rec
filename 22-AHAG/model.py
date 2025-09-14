import torch
import torch.nn as nn
import torch.nn.functional as F
from gensim.models import KeyedVectors

import math

class AHAG(nn.Module):
    def __init__(self, config):
        super(AHAG, self).__init__()
        self.config = config
        #-------------PositionalSelfAttentionLayer-------------
        self.uPASLayer = PositionalSelfAttentionLayer(config,'user')
        self.iPASLayer = PositionalSelfAttentionLayer(config,'item')

        self.init_embedding()

        #--------------HighOrderAttentionLayer------------------
        self.iHOALayer = HighOrderAttentionLayer(config)
        self.uHOALayer = HighOrderAttentionLayer(config)

        self.coAtt = CoAttentionLayer(config)
        #--------------ConvolutionalPoolingLayer----------------
        self.uCPLayer = ConvolutionalPoolingLayer(config)
        self.iCPLayer = ConvolutionalPoolingLayer(config)

        #------Dynamic Interaction Component + GatingNet--------
        self.uFusionGatingNet = IDRevFusionGatingNet(config)
        self.iFusionGatingNet = IDRevFusionGatingNet(config)

        self.UIGatingNet = UIGatingNet(config)
        #-----------------------NFM-----------------------------
        self.NFM = NFM(config)
    
    def init_embedding(self):
        w2v = self.config.glove_w2v
        print(w2v.vectors.shape)
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(self.config.device_id)
        self.uPASLayer.text_embedding.weight.data.copy_(w2v_vectors)
        self.iPASLayer.text_embedding.weight.data.copy_(w2v_vectors)

    def forward(self, user_review, item_review, user_masks, item_masks, uid, iid):
        user_review, user_masks = user_review.to(self.config.device), user_masks.to(self.config.device)
        item_review, item_masks = item_review.to(self.config.device), item_masks.to(self.config.device)
        uid, iid = uid.to(self.config.device), iid.to(self.config.device)
        
        u_rev_emb, u_id_emb = self.uPASLayer(user_review, uid, user_masks)
        i_rev_emb, i_id_emb = self.iPASLayer(item_review, iid, item_masks)

        u_ho_feature = self.iHOALayer(u_rev_emb)
        i_ho_feature = self.uHOALayer(i_rev_emb)
        user_pooling, item_pooling = self.coAtt(u_ho_feature, i_ho_feature)

        user_rev_feature = self.uCPLayer(user_pooling)
        item_rev_featrue = self.iCPLayer(item_pooling)

        u_feature = self.uFusionGatingNet(user_rev_feature, u_id_emb)
        i_feature_1 = self.iFusionGatingNet(item_rev_featrue, i_id_emb)

        i_feature = self.UIGatingNet(u_feature, i_feature_1)

        feature = torch.concat([u_feature, i_feature], dim=1)
        score = self.NFM(feature, uid, iid)
        return score


#---------------------------------------------------------------------------------------------------------
class PositionalSelfAttentionLayer(nn.Module):
    def __init__(self, config, net_type = 'user'):
        super(PositionalSelfAttentionLayer, self).__init__()
        self.config = config

        self.text_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        if net_type == 'user':
            self.id_embedding = nn.Embedding(config.user_num, config.n_latent)
        else:
            self.id_embedding = nn.Embedding(config.item_num, config.n_latent)
        self.multi_attn = nn.MultiheadAttention(config.embedding_dim, config.num_heads, dropout=config.dropout, batch_first=True)
        self.layerNorm1 = nn.LayerNorm(config.embedding_dim)
        self.pos_encode = PositionalEncoding(config)

        self.fc = nn.Sequential(
            nn.Linear(config.embedding_dim, config.embedding_dim),
            nn.ReLU(),
            nn.Linear(config.embedding_dim, config.embedding_dim)
        )
        self.layerNorm2 = nn.LayerNorm(config.embedding_dim)
    
    def forward(self, review, id, mask):
        """
        review:[batch, len]
        review_mask:[b, len]
        """

        # [batch, len, dim]
        rev_emb_out = self.text_embedding(review)
        # [batch, nf]
        id_emb_out = self.id_embedding(id)

        # [b, len, 1]
        padding_masks = mask.bool()
        padding_masks = ~padding_masks

        # [b, len, dim]
        multi_out, _ = self.multi_attn(rev_emb_out, rev_emb_out, rev_emb_out, key_padding_mask=padding_masks)
        multi_out = self.layerNorm1(rev_emb_out)
        multi_out += self.pos_encode(rev_emb_out)

        ff_out = self.fc(multi_out) + multi_out

        return self.layerNorm2(ff_out), id_emb_out

class PositionalEncoding(nn.Module):
    def __init__(self, config, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.config = config

        #pe = torch.zeros(max_len, config.embedding_dim).cpu()
        pe = torch.zeros(max_len, config.embedding_dim).cuda(self.config.device_id)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, config.embedding_dim, 2).float() * (-math.log(10000.0) / config.embedding_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.pe = pe.unsqueeze(0).transpose(0, 1)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)
    
#---------------------------------------------------------------------------------------------------------
class HighOrderAttentionLayer(nn.Module):
    def __init__(self, config):
        super(HighOrderAttentionLayer, self).__init__()
        self.conv1 = nn.Conv2d(
            config.input_channel, 
            config.filters_num,
            (1, config.embedding_dim)
        )
        self.relu = nn.ReLU()

        self.conv2 = nn.Conv2d(
            config.input_channel, 
            config.filters_num,
            (1, config.filters_num)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, inputs):
        """
        inputs:[b, len, dim]
        """
        #[b, 1, len, dim]
        x = inputs.unsqueeze(1)
        
        #[b, outch, len, 1] -> [b, 1, len, outch]
        conv_out = self.conv1(x).transpose(1, 3)
        conv_out = self.relu(conv_out)

        #[b, len, outch]
        conv_att_out = self.conv2(conv_out).squeeze(3).transpose(1,2)
        conv_att_out = self.sigmoid(conv_att_out)

        #[b, len, outch]
        conv_feature = conv_att_out * inputs

        return conv_feature

class CoAttentionLayer(nn.Module):
    def __init__(self, config):
        super(CoAttentionLayer, self).__init__()
        self.weights4u = nn.Parameter(torch.randn(config.filters_num, 1))
        self.weights4i = nn.Parameter(torch.randn(config.filters_num, 1))
        self.weight4mlu = nn.Parameter(torch.randn(1, config.filters_num))

    def forward(self, f_u, f_i):
        """
        f_u = f_i: [b, len, outch] (outch=emb_dim)
        ulen和ilen都是len，为了弄清楚att本质用ulen和ilen标识
        """
        #[b, ulen, 1]
        out_u = f_u @ self.weights4u
        #[b, 1, ilen]
        out_i = (f_i @ self.weights4i).transpose(1,2)
        
        #[b, len, outch] @ [b, out, len]
        out_mlu = f_u * self.weight4mlu @ f_i.transpose(1,2)

        #[b, ulen, ilen]
        intera_out = out_u + out_i + out_mlu

        #[b, ulen]
        u_intera_att = F.softmax(torch.mean(F.tanh(intera_out), dim=2), dim=-1).unsqueeze(2)
        #[b, ilen]
        i_intera_att = F.softmax(torch.mean(F.tanh(intera_out), dim=1), dim=-1).unsqueeze(2)

        #[b, len, dim]
        user_pooling = f_u * u_intera_att
        item_pooling = f_i * i_intera_att

        return user_pooling, item_pooling

#----------------------------------------------------------------------------------------------
class ConvolutionalPoolingLayer(nn.Module):
    def __init__(self, config):
        super(ConvolutionalPoolingLayer, self).__init__()
        self.conv1 = nn.Conv2d(
                config.input_channel, 
                config.filters_num, 
                (3, config.embedding_dim)
            )
        self.bias1 = nn.Parameter(torch.randn(config.filters_num))

        self.conv2 = nn.Conv2d(
                config.input_channel, 
                config.filters_num, 
                (4, config.embedding_dim)
            )
        self.bias2 = nn.Parameter(torch.randn(config.filters_num))

        self.conv3 = nn.Conv2d(
                config.input_channel, 
                config.filters_num, 
                (5, config.embedding_dim)
            )
        self.bias3 = nn.Parameter(torch.randn(config.filters_num))

        self.linear_feature = nn.Linear(3 * config.filters_num, config.n_latent)
    
    def forward(self, X):
        """
        X:[b, len, dim]
        """
        #[b, 1, len, dim]
        X = X.unsqueeze(1)
        #[b, len, outch]
        conv1_out = self.conv1(X).squeeze(-1).transpose(1, 2) + self.bias1
        #[b, out, len]
        conv1_out = conv1_out.transpose(1, 2)
        #[b, outch]
        conv1_out = F.avg_pool1d(conv1_out, conv1_out.size(-1)).squeeze(-1)

        conv2_out = self.conv2(X).squeeze(-1).transpose(1, 2) + self.bias1
        conv2_out = conv2_out.transpose(1, 2)
        conv2_out = F.avg_pool1d(conv2_out, conv2_out.size(-1)).squeeze(-1)

        conv3_out = self.conv3(X).squeeze(-1).transpose(1, 2) + self.bias1
        conv3_out = conv3_out.transpose(1, 2)
        conv3_out = F.avg_pool1d(conv3_out, conv3_out.size(-1)).squeeze(-1)

        #[b, 3*outch]
        ct_out = torch.concat([conv1_out, conv2_out, conv3_out], dim=1)

        #[b, n_latent]
        return self.linear_feature(ct_out)

#------------------------------------------------------------------------------------------
class IDRevFusionGatingNet(nn.Module):
    def __init__(self, config):
        super(IDRevFusionGatingNet, self).__init__()
        n_latent = config.n_latent
        self.W_gating = nn.Parameter(torch.randn(n_latent, n_latent))
        self.W_gate = nn.Parameter(torch.randn(n_latent, n_latent))
        self.W_vgate = nn.Parameter(torch.randn(n_latent, n_latent))
        self.b_gate = nn.Parameter(torch.randn(n_latent))
    
    def forward(self, r_feature, id_emb):
        """
        [b, n_latent]
        """
        feature_rate = F.sigmoid((r_feature+id_emb) @ self.W_gating) + self.b_gate
        fusion_feature = (1-feature_rate) * id_emb + feature_rate * r_feature
        fusion_feature = F.sigmoid(id_emb @ self.W_gate + fusion_feature @ self.W_vgate)
        fusion_feature = fusion_feature * F.tanh(fusion_feature @ self.W_vgate + self.b_gate)
        feature_enhanced = id_emb + fusion_feature

        return feature_enhanced

class UIGatingNet(nn.Module):
    def __init__(self, config):
        super(UIGatingNet, self).__init__()
        n_latent = config.n_latent
        self.W_igate = nn.Parameter(torch.randn(n_latent, n_latent))
        self.W_ugate = nn.Parameter(torch.randn(n_latent, n_latent))
        self.b_gate = nn.Parameter(torch.randn(n_latent))
    
    def forward(self, u_f, i_f):
        feature_gate = F.sigmoid(u_f @ self.W_ugate + i_f @ self.W_igate + self.b_gate)
        i_feature = i_f * feature_gate
        return i_feature

#---------------------------------NFM-----------------------------------------
class NFM(nn.Module):
    '''
    Neural FM
    '''
    def __init__(self, config):
        super(NFM, self).__init__()
        dim = config.n_latent * 2
        # ---------------------------fc_linear------------------------------
        self.fc = nn.Linear(dim, 1)
        # ------------------------------FM----------------------------------
        self.fm_V = nn.Parameter(torch.randn(config.dim_V, dim))
        self.nfm_fc = nn.Sequential(
            nn.Linear(config.dim_V, config.dim_V),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(config.dim_V, 1, bias=False),
        )
        self.init_weight()

    def init_weight(self):
        nn.init.uniform_(self.fc.weight, -0.1, 0.1)
        nn.init.constant_(self.fc.bias, 0.1)
        nn.init.uniform_(self.fm_V, -0.1, 0.1)

    def forward(self, input_vec, user_id, item_id):
        fm_linear_part = self.fc(input_vec)
        fm_interactions_1 = torch.mm(input_vec, self.fm_V.t())
        fm_interactions_1 = torch.pow(fm_interactions_1, 2)

        fm_interactions_2 = torch.mm(torch.pow(input_vec, 2), torch.pow(self.fm_V, 2).t())
        bilinear = 0.5 * (fm_interactions_1 - fm_interactions_2)

        out = self.nfm_fc(bilinear) + fm_linear_part
        return out

