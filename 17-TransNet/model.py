import torch
from torch import nn

import gensim


class CNN(nn.Module):

    def __init__(self, config, word_dim, review_count=1):
        super(CNN, self).__init__()

        self.kernel_count = config.kernel_count

        self.conv = nn.Sequential(
            nn.Conv1d(
                in_channels=word_dim,
                out_channels=config.kernel_count,
                kernel_size=config.kernel_size,
                padding=(config.kernel_size - 1) // 2),  # out shape(new_batch_size, kernel_count, review_length)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, config.max_len)),  # out shape(new_batch_size,kernel_count,1)
        )

        self.linear = nn.Sequential(
            nn.Linear(config.kernel_count, config.cnn_out_dim),
            nn.Tanh(),
        )

    def forward(self, vec):  # input shape(new_batch_size, review_length, word2vec_dim)
        latent = self.conv(vec.transpose(1,2))  # output shape(new_batch_size, kernel_count, 1)
        latent = latent.reshape(-1, self.kernel_count)
        latent = self.linear(latent)
        return latent  # output shape(batch_size, cnn_out_dim)


class FactorizationMachine(nn.Module):

    def __init__(self, in_dim, k):  # in_dim=cnn_out_dim
        super(FactorizationMachine, self).__init__()
        self.v = nn.Parameter(torch.full([in_dim, k], 0.001))
        self.linear = nn.Linear(in_dim, 1)
        self.linear.weight.data.normal_(mean=0, std=0.001)

    def forward(self, x):
        linear_part = self.linear(x)  # input shape(batch_size, cnn_out_dim), output shape(batch_size, 1)
        inter_part1 = torch.mm(x, self.v)
        inter_part2 = torch.mm(x ** 2, self.v ** 2)
        pair_interactions = torch.sum(inter_part1 ** 2 - inter_part2, dim=1)
        output = linear_part.t() + 0.5 * pair_interactions
        return output.view(-1, 1)  # output shape(batch_size, 1)


class TransNet(nn.Module):

    def __init__(self, config):
        super(TransNet, self).__init__()
        self.config = config

        #--------------------------------Embedding-----------------------------------------
        w2v = self.config.w2v
        w2v_vectors = torch.from_numpy(w2v.vectors).cuda(device=self.config.device_id)
        self.word_embedding = nn.Embedding.from_pretrained(w2v_vectors).requires_grad_(False)
        
        #-------------------------------CNN-------------------------------------------------
        self.cnn_u = CNN(config, word_dim=config.word_dim, review_count=config.max_len)
        self.cnn_i = CNN(config, word_dim=config.word_dim, review_count=config.max_len)
        self.transform = nn.Sequential(
            nn.Linear(config.cnn_out_dim * 2, config.cnn_out_dim),
            nn.Tanh(),
            nn.Linear(config.cnn_out_dim, config.cnn_out_dim),
            nn.Tanh(),
            nn.Dropout(p=config.drop_out)
        )
        for m in self.transform.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.normal_(mean=0, std=0.1).clamp_(-1, 1)
                nn.init.constant_(m.bias.data, 0.1)

        #-------------------------------FM------------------------------------------
        self.emb_u = nn.Embedding(config.user_num, config.cnn_out_dim, padding_idx=0)
        self.emb_i = nn.Embedding(config.item_num, config.cnn_out_dim, padding_idx=0)
        self.fm = FactorizationMachine(in_dim=config.cnn_out_dim * 3, k=8)

    def forward(self, user_doc, item_doc, uid, iid):  # shape(batch_size, review_count, review_length)
        u_vec = self.word_embedding(user_doc)
        i_vec = self.word_embedding(item_doc)

        user_latent = self.cnn_u(u_vec)
        item_latent = self.cnn_i(i_vec)

        concat_latent = torch.cat((user_latent, item_latent), dim=1)
        trans_latent = self.transform(concat_latent)

        omega_u = self.emb_u(uid)
        omega_i = self.emb_i(iid)
        latent = torch.cat([omega_u, omega_i, trans_latent], dim=1)
        prediction = self.fm(latent)

        return prediction