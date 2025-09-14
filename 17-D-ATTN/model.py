import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

class D_ATTN(nn.Module):

    def __init__(self, config):
        super(D_ATTN, self).__init__()
        self.config = config

        self.user_word_embs = nn.Embedding(config.vocab_size, config.word_dim)  # vocab_size * 100
        self.item_word_embs = nn.Embedding(config.vocab_size, config.word_dim)  # vocab_size * 100

        self.localAttentionLayer_user = LocalAttention(config)
        self.globalAttentionLayer_user = GlobalAttention(config)
        self.localAttentionLayer_item = LocalAttention(config)
        self.globalAttentionLayer_item = GlobalAttention(config)
        self.fcLayer = nn.Sequential(
            nn.Linear(config.filters_num*4, config.hidden_size),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.n_latent),
        )

        self.init_param()

    def forward(self, user_doc, item_doc):
        x_user = self.user_word_embs(user_doc)
        x_item = self.item_word_embs(item_doc)

        # user
        local_user = self.localAttentionLayer_user(x_user)
        global1_user, global2_user, global3_user = self.globalAttentionLayer_user(x_user)
        out_user = torch.cat((local_user, global1_user, global2_user, global3_user), 1)
        out_user = out_user.view(out_user.size(0), -1)
        out_user = self.fcLayer(out_user)

        # item
        local_item = self.localAttentionLayer_item(x_item)
        global1_item, global2_item, global3_item = self.globalAttentionLayer_item(x_item)
        out_item = torch.cat((local_item, global1_item, global2_item, global3_item), 1)
        out_item = out_item.view(out_item.size(0), -1)
        out_item = self.fcLayer(out_item)

        score = torch.sum(out_user * out_item, dim=1).unsqueeze(1)

        return score
    
    def init_param(self):
        w2v = self.config.glove_w2v
        print(w2v.vectors.shape)
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.user_word_embs.weight.data.copy_(w2v_vectors)
        self.item_word_embs.weight.data.copy_(w2v_vectors)

class LocalAttention(nn.Module):
    def __init__(self, config):
        super(LocalAttention, self).__init__()

        self.attention_layer = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=(config.kernel_size, config.word_dim),padding=((config.kernel_size-1)//2, 0)),
            nn.Sigmoid())

        self.cnn = nn.Sequential(
            nn.Conv2d(1, config.filters_num, kernel_size=(1, config.word_dim)),
            nn.Tanh(),
            nn.MaxPool2d((config.doc_len, 1))
        )

    def forward(self, x):
        x = x.unsqueeze(1)

        att_scores = self.attention_layer(x)
        out = x * att_scores
        out = self.cnn(out)

        return out


class GlobalAttention(nn.Module):
    def __init__(self, config):
        super(GlobalAttention, self).__init__()

        self.attention_layer = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=(config.doc_len, config.word_dim)),
            nn.Sigmoid()
        )

        self.cnn_1 = nn.Sequential(
            nn.Conv2d(1, config.filters_num, kernel_size=(2, config.word_dim)),
            nn.Tanh(),
            nn.MaxPool2d((config.doc_len - 2 + 1, 1)))

        self.cnn_2 = nn.Sequential(
            nn.Conv2d(1, config.filters_num, kernel_size=(3, config.word_dim)),
            nn.Tanh(),
            nn.MaxPool2d((config.doc_len - 3 + 1, 1)))

        self.cnn_3 = nn.Sequential(
            nn.Conv2d(1, config.filters_num, kernel_size=(4, config.word_dim)),
            nn.Tanh(),
            nn.MaxPool2d((config.doc_len - 4 + 1, 1)))

    def forward(self, x):
        x = x.unsqueeze(1)
        att_score = self.attention_layer(x)
        out = x.mul(att_score)
        out_1 = self.cnn_1(out)
        out_2 = self.cnn_2(out)
        out_3 = self.cnn_3(out)
        return (out_1, out_2, out_3)
