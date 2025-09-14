import torch as t
import torch.nn as nn
import torch.nn.init as init
from torch_geometric.data import Data
import torch_geometric.data as gda
from torch_geometric.nn import global_max_pool as gmp
from model.layer import GraphPool
from model.layer import GAT


class RGNN(nn.Module):
    def __init__(self, config, args):
        super().__init__()
        self.args = args
        self.user_embedding = nn.Embedding(config['n_users'], args.dim)
        self.item_embedding = nn.Embedding(config['n_items'], args.dim)
        self.word_embedding = nn.Embedding(config['n_words'], args.word_dim)
        self.agg_u = nn.Linear(
            args.hidd_dim, args.dim)
        self.agg_i = nn.Linear(
            args.hidd_dim, args.dim)
        self.conv_u = nn.ModuleList(
            [GAT(args.word_dim, args.hidd_dim, num_relation=4)])
        self.conv_i = nn.ModuleList(
            [GAT(args.word_dim, args.hidd_dim, num_relation=4)])
        for _ in range(args.num_layers - 1):
            self.conv_u.append(
                GAT(args.hidd_dim, args.hidd_dim, num_relation=4))
            self.conv_i.append(
                GAT(args.hidd_dim, args.hidd_dim, num_relation=4))
        self.trans_u = nn.ModuleList(
            [nn.Linear(args.dim, args.hidd_dim) for _ in range(args.num_layers)])
        self.trans_i = nn.ModuleList(
            [nn.Linear(args.dim, args.hidd_dim) for _ in range(args.num_layers)])
        self.trans_w = nn.ModuleList(
            [nn.Linear(args.hidd_dim, args.dim) for _ in range(args.num_layers)])
        self.interaction_u = nn.Linear(args.dim, args.dim)
        self.interaction_i = nn.Linear(args.dim, args.dim)
        self.fm = FM(args, config)
        self.pool = GraphPool(args.hidd_dim)
        self.Batch = gda.Batch()
        self.Dropout = nn.Dropout(args.dropout)
        init.xavier_uniform_(self.user_embedding.weight)
        init.xavier_uniform_(self.item_embedding.weight)
        init.xavier_uniform_(self.word_embedding.weight)    

    def forward(self, uid_batch, iid_batch, u_nodes, u_adj_ind, u_adj_tp, i_nodes, i_adj_ind, i_adj_tp):
        self.u_e = self.user_embedding(uid_batch)
        self.i_e = self.item_embedding(iid_batch)
        u_temp, i_temp = [], []
        for i in range(len(u_nodes)):
            u_x = self.word_embedding(u_nodes[i])
            u_temp.append(
                Data(x=u_x, edge_index=u_adj_ind[i], edge_attr=u_adj_tp[i].unsqueeze(1)))
            i_x = self.word_embedding(i_nodes[i])
            i_temp.append(
                Data(x=i_x, edge_index=i_adj_ind[i], edge_attr=i_adj_tp[i].unsqueeze(1)))
        u_graph = self.Batch.from_data_list(u_temp)
        i_graph = self.Batch.from_data_list(i_temp)
        u_em = [self.trans_u[i](self.u_e)
                for i in range(self.args.num_layers)]
        i_em = [self.trans_i[i](self.i_e)
                for i in range(self.args.num_layers)]
        u_pool_e = self.conv_pool(u_em, u_graph, self.conv_u)
        i_pool_e = self.conv_pool(i_em, i_graph, self.conv_i)
        user_rep = t.relu(self.interaction_u(self.u_e))
        item_rep = t.relu(self.interaction_i(self.i_e))
        user_vc = t.cat((user_rep, u_pool_e), -1)
        item_vc = t.cat((item_rep, i_pool_e), -1)
        cat_fea = t.cat([user_vc, item_vc], dim=-1)
        pre_rate = self.fm(cat_fea, uid_batch, iid_batch).squeeze(1)
        return pre_rate

    def conv_pool(self, ui_em, graph, conv_ui):
        pool_e = []
        review_e, edge_index, edge_attr, batch = graph.x, graph.edge_index, graph.edge_attr, graph.batch.cuda()
        for i in range(self.args.num_layers):
            review_e = conv_ui[i](
                review_e, batch, edge_index, edge_attr.squeeze())
            review_e, edge_index, edge_attr, batch, _ = self.pool(
                ui_em[i], review_e, edge_index, edge_attr, batch)
            out = gmp(review_e, batch)
            out = t.relu(self.trans_w[i](out))
            pool_e.append(out)
        out_e = t.cat(pool_e, -1)  # (batch, layer_num*dim)
        return out_e


class FM(nn.Module):

    def __init__(self, arg, config):
        super(FM, self).__init__()
        dim = (arg.dim + arg.factors) * arg.num_layers * 2
        # ---------------------------fc_linear------------------------------
        self.fc = nn.Linear(dim, 1)
        # ------------------------------FM----------------------------------
        self.fm_V = nn.Parameter(t.randn(dim, dim))

        # ----------------------------bias---------------------------------
        self.b_users = nn.Parameter(t.randn(config["n_users"], 1))
        self.b_items = nn.Parameter(t.randn(config["n_items"], 1))
        self.b_glo = nn.Parameter(t.randn(1))

        self.init_weight()

    def init_weight(self):
        nn.init.uniform_(self.fc.weight, -0.05, 0.05)
        nn.init.constant_(self.fc.bias, 0.0)
        nn.init.uniform_(self.fm_V, -0.05, 0.05)
        nn.init.uniform_(self.b_users, a=0.5, b=1.5)
        nn.init.uniform_(self.b_items, a=0.5, b=1.5)
        nn.init.uniform_(self.b_glo, a=-0.5, b=0.5)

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

        fm_output = 0.5 * t.sum(fm_interactions_1 - fm_interactions_2, 1, keepdim=True) + fm_linear_part
        return fm_output

    def forward(self, feature, user_id, item_id):
        fm_out = self.build_fm(feature)
        return fm_out + self.b_users[user_id] + self.b_items[item_id]
