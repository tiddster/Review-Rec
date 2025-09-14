import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

import gensim


class ANR(nn.Module):
    def __init__(self, config):
        super(ANR, self).__init__()
        self.config = config
        #---------------------------Embedding------------------------------
        self.user_word_embs = nn.Embedding(config.vocab_size, config.word_dim).requires_grad_(False)  # vocab_size * 300
        self.item_word_embs = nn.Embedding(config.vocab_size, config.word_dim).requires_grad_(False)  # vocab_size * 300
        #-------------------Aspect Representation Learning--------------------
        self.shared_ANR_ARL = ANR_ARL(config)

        #-------------------Aspect Importance Learning--------------------
        self.ANR_AIE = ANR_AIE(config)

        #-------------------Prediction-----------------------
        self.ANR_PRED = ANR_PRED(config)    

        self.init_params

    def init_params(self):
        w2v = self.config.glove_w2v
        print(w2v.vectors.shape)
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.user_word_embs.weight.data.copy_(w2v_vectors)
        self.item_word_embs.weight.data.copy_(w2v_vectors)
    
    def forward(self, user_doc, item_doc, uid, iid):
        userDocEmbed = self.user_word_embs(user_doc).detach()
        itemDocEmbed = self.item_word_embs(item_doc).detach()

        userAspAttn, userAspDoc = self.shared_ANR_ARL(userDocEmbed)
        itemAspAttn, itemAspDoc = self.shared_ANR_ARL(itemDocEmbed)

        userCoAttn, itemCoAttn = self.ANR_AIE(userAspDoc, itemAspDoc)

        score = self.ANR_PRED(userCoAttn, itemCoAttn, uid, iid)

        return score


class ANR_ARL(nn.Module):
    def __init__(self, config):
        super(ANR_ARL, self).__init__()
        self.config = config
        self.aspEmbed = nn.Embedding(config.num_aspects, config.ctx_win_size * config.h1)
        self.aspProj = nn.Parameter(torch.Tensor(config.num_aspects, config.word_dim, config.h1), requires_grad = True)

        self.aspEmbed.weight.data.uniform_(-0.01, 0.01)
        self.aspProj.data.uniform_(-0.01, 0.01)

    def forward(self, doc_input):
        b, _, _ = doc_input.shape
        lst_aspAttn = []
        lst_aspRep = []
        for a in range(self.config.num_aspects):
            #-----------------ABS Embedding-------------------------------
            #[b, len, h1]
            aspProjDoc = torch.matmul(doc_input, self.aspProj[a])

            asp_inputs = torch.LongTensor(b, 1).fill_(a).cuda(device=self.config.device_id)
            #[b, win*h1, 1]
            aspEmbedOut = self.aspEmbed(asp_inputs).unsqueeze(2)

            #-----------------Aspect Learning-------------------------------
            pad_size = int( (self.config.ctx_win_size - 1) / 2 )
            #[b, (pad+len+pad), h1]
            aspProjDoc_padded = F.pad(aspProjDoc, (0, 0, pad_size, pad_size), "constant", 0)
            #[b, (pad+len+pad), h1*win]
            aspProjDoc_padded = aspProjDoc_padded.unfold(1, self.config.ctx_win_size, 1)
            aspProjDoc_padded = aspProjDoc_padded.contiguous().view(-1, self.config.max_len, self.config.ctx_win_size * self.config.h1)

            #[b, len, 1]
            aspAttn = aspProjDoc_padded @ aspEmbedOut.squeeze(1).transpose(1,2)
            aspAttn = F.softmax(aspAttn, dim = 1)
            #[b, len, h1]
            aspRep = aspAttn * aspProjDoc
            #[b, h1]
            aspRep = torch.sum(aspRep, dim = 1).unsqueeze(2)

            lst_aspAttn.append(aspAttn)
            lst_aspRep.append(aspRep)
        
        aspAttn_out = torch.cat(lst_aspAttn, dim = 2)
        aspRep_out = torch.cat(lst_aspRep, dim = 2)
        return aspAttn_out, aspRep_out

class ANR_AIE(nn.Module):
    def __init__(self, config):
        super(ANR_AIE, self).__init__()
        self.config = config
        self.W_a = nn.Parameter(torch.Tensor(self.config.h1, self.config.h1), requires_grad = True)

		# User "Projection": A (h2 x h1) weight matrix, and a (h2 x 1) vector
        self.W_u = nn.Parameter(torch.Tensor(self.config.h2, self.config.h1), requires_grad = True)
        self.w_hu = nn.Parameter(torch.Tensor(self.config.h2, 1), requires_grad = True)

		# Item "Projection": A (h2 x h1) weight matrix, and a (h2 x 1) vector
        self.W_i = nn.Parameter(torch.Tensor(self.config.h2, self.config.h1), requires_grad = True)
        self.w_hi = nn.Parameter(torch.Tensor(self.config.h2, 1), requires_grad = True)


		# Initialize all weights using random uniform distribution from [-0.01, 0.01]
        self.W_a.data.uniform_(-0.1, 0.1)

        self.W_u.data.uniform_(-0.1, 0.1)
        self.w_hu.data.uniform_(-0.1, 0.1)

        self.W_i.data.uniform_(-0.1, 0.1)
        self.w_hi.data.uniform_(-0.1, 0.1)
    
    def forward(self, userAspRep, itemAspRep):
        '''
        [b, h1, na]
        '''
        #[b, na, h1]
        affinityMatrix = userAspRep.transpose(1, 2) @ self.W_a
        #[b, na, na]
        affinityMatrix = affinityMatrix @ itemAspRep
        affinityMatrix = F.relu(affinityMatrix)

        #--------------------------User Importance-------------------------------
        #[b, h2, na]
        H_u_1 = torch.matmul(self.W_u, userAspRep)
        H_u_2 = torch.matmul(self.W_i, itemAspRep)
        #[b, h2, na] @ #[b, na, na] = [b, h2, na]
        H_u_2 = torch.matmul(H_u_2, torch.transpose(affinityMatrix, 1, 2))
        #[b, h2, na]
        H_u = F.relu(H_u_1 + H_u_2)
        
        #[b, na, 1]
        userAspImpt = torch.matmul(self.w_hu.transpose(0, 1), H_u).transpose(1, 2)
        userAspImpt = F.softmax(userAspImpt, dim = 1)
        userAspOut = userAspRep.transpose(1, 2) * userAspImpt

        #-------------------------Item Importance-------------------------------
        H_i_1 = torch.matmul(self.W_i, itemAspRep)
        H_i_2 = torch.matmul(self.W_u, userAspRep)
        H_i_2 = torch.matmul(H_i_2, affinityMatrix)
        H_i = H_i_1 + H_i_2

        itemAspImpt = torch.matmul(self.w_hi.transpose(0, 1), H_i).transpose(1, 2)
        itemAspImpt = F.softmax(itemAspImpt, dim = 1)
        itemAspOut = itemAspRep.transpose(1, 2) * itemAspImpt

        return userAspOut, itemAspOut
    
class ANR_PRED(nn.Module):
    def __init__(self, config):
        super(ANR_PRED, self).__init__()
        self.config = config

        self.userFC = nn.Sequential(
            nn.Linear(config.num_aspects * config.h1, config.h1),
            nn.Dropout(config.drop_out)
        )
        self.itemFC = nn.Sequential(
            nn.Linear(config.num_aspects * config.h1, config.h1),
            nn.Dropout(config.drop_out)
        )

        self.predictionFC = nn.Linear(2 * config.h1, 1)

        # ----------------------------bias---------------------------------
        self.b_users = nn.Parameter(torch.randn(config.user_num, 1))
        self.b_items = nn.Parameter(torch.randn(config.item_num, 1))
        self.b_glo = nn.Parameter(torch.randn(1))

    def forward(self, user_fea, item_fea, uid, iid):
        """
        实际上形式是MLP预测
        """
        b, _, _ = user_fea.shape
        user_fea = user_fea.reshape(b, -1)
        item_fea = item_fea.reshape(b, -1)

        absUserRep = F.relu(self.userFC(user_fea))
        absItemRep = F.relu(self.itemFC(item_fea))

        userItemRep = torch.cat((absUserRep, absItemRep), 1)
        score = self.predictionFC(userItemRep)
        return score + self.b_users[uid] + self.b_items[iid] + self.b_glo