import torch as t
import torch.optim as optim
from model.data_loader import GraphData
from model.model import RGNN
import numpy as np
import argparse
import random
from time import time
import sys

import math
from config import CONFIG

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import test_log


def gpu(batch, is_long=True, use_cuda=True):
    if is_long:
        batch = t.LongTensor(batch)
    else:
        batch = t.FloatTensor(batch)
    if use_cuda:
        batch = batch.cuda()
    return batch


def early_stopping(val_mse, min_mse, stopping_step, args):
    # early stopping strategy:
    if min_mse is None or val_mse <= min_mse:
        stopping_step = 0
    else:
        stopping_step += 1
    if stopping_step >= args.flag_step:
        should_stop = True
    else:
        should_stop = False
    return stopping_step, should_stop


def train_model(args):
    print('################Training model###################')
    stopping_step = 0
    min_mse = 9999
    for epoch in range(1, 51):
        t1 = time()
        train_mse = train()
        t2 = time()
        val_mse, val_rmse, val_mae = test(dtype='eval')
        min_mse = min(min_mse, val_mse)
        print('epoch{: d}: train_time:{: .2f}s, train_mse:{: .4f}'.format(
            epoch, t2 - t1, train_mse))
        print('val_mse:{: .4f}'.format(val_mse), 'val_rmse:{: .4f}'.format(val_rmse), 'val_mae:{: .4f}'.format(val_mae))
        stopping_step, should_stop = early_stopping(val_mse, min_mse, stopping_step, args)
        if should_stop:
            break
    test_mse, test_rmse, test_mae = test(dtype='test')
    print('test_mse: {:.4f}'.format(test_mse))
    print('test_rmse: {:.4f}'.format(test_rmse))
    print('test_mae: {:.4f}'.format(test_mae))


def train():
    model.train()
    epoch_mse = 0.0
    optimizer.zero_grad()
    for uid_batch, iid_batch, rate_batch, user_info, item_info in data_generator.generate_batch(data_type='train'):
        uid_batch = gpu(uid_batch)
        iid_batch = gpu(iid_batch)
        rate_batch = gpu(rate_batch, is_long=False)
        u_nodes = [gpu(nodes) for nodes in user_info[0]]
        u_adj_ind = [gpu(adj) for adj in user_info[1]]
        u_adj_type = [gpu(val) for val in user_info[2]]
        i_nodes = [gpu(nodes) for nodes in item_info[0]]
        i_adj_ind = [gpu(adj) for adj in item_info[1]]
        i_adj_type = [gpu(val) for val in item_info[2]]
        preds = model(uid_batch, iid_batch, u_nodes, u_adj_ind,
                      u_adj_type, i_nodes, i_adj_ind, i_adj_type)
        loss = loss_function(preds, rate_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_mse += loss.item()
    train_mse = epoch_mse / data_generator.train_length
    return train_mse


def test(dtype):
    model.eval()
    epoch_loss = 0.0
    epoch_mae = 0.0
    if dtype == 'eval':
        data_length = data_generator.eval_length
    elif dtype == 'test':
        data_length = data_generator.test_length
    else:
        sys.exit()
    for uid_batch, iid_batch, rate_batch, user_info, item_info in data_generator.generate_batch(data_type=dtype):
        uid_batch = gpu(uid_batch)
        iid_batch = gpu(iid_batch)
        rate_batch = gpu(rate_batch, is_long=False)
        u_nodes = [gpu(nodes) for nodes in user_info[0]]
        u_adj_ind = [gpu(adj) for adj in user_info[1]]
        u_adj_type = [gpu(val) for val in user_info[2]]
        i_nodes = [gpu(nodes) for nodes in item_info[0]]
        i_adj_ind = [gpu(adj) for adj in item_info[1]]
        i_adj_type = [gpu(val) for val in item_info[2]]
        preds = model(uid_batch, iid_batch, u_nodes, u_adj_ind,
                      u_adj_type, i_nodes, i_adj_ind, i_adj_type)
        
        loss = loss_function(preds, rate_batch)
        mae_loss = mae_function(preds, rate_batch)
        epoch_loss += loss.item()
        epoch_mae += mae_loss.item()
    final_mse = epoch_loss / data_length
    final_rmse = math.sqrt(final_mse)
    final_mae = epoch_mae / data_length
    result =f"""
    | mse:{final_mse:.4f}, mae:{final_mae:.4f} |
    """
    if dtype == 'test':
        test_log(c, model, result, (uid_batch, iid_batch, u_nodes, u_adj_ind, u_adj_type, i_nodes, i_adj_ind, i_adj_type))
    return final_mse, final_rmse, final_mae


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    c = CONFIG()

    # Digital_Music_5
    # Musical_Instruments_5
    # Office_Products_5
    # Video_Games_5
    parser.add_argument('--dataset', type=str,
                        default=f'{c.file_name}', help='type of dataset')
    parser.add_argument('--batch_size', type=int, default=c.batch_size,
                        help='size of batch of data')
    parser.add_argument('--num_layers', type=int,
                        default=2, help='number of GAT layer')
    parser.add_argument('--dim', type=int, default=16,
                        help='dim of user/item embedding')
    parser.add_argument('--word_dim', type=int, default=16,
                        help='dim of word embedding')
    parser.add_argument('--hidd_dim', type=int, default=8,
                        help='dim of graph node in TGAT')
    parser.add_argument('--factors', type=int, default=8,
                        help='dim of bilinear interaction')
    
    parser.add_argument('--flag_step', type=int, default=2,
                        help='early stop')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='learning rate')
    parser.add_argument('--l2_re', type=float,
                        default=0.01, help='weight of l2')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epoch')
    parser.add_argument('--dropout', type=float,
                        default=0, help='dropout rate')
    args = parser.parse_known_args()[0]
    
    t.cuda.set_device(c.device_id)
    data_generator = GraphData(args)
    c.user_num = data_generator.n_users
    c.item_num = data_generator.n_items
    c.vocab_size = data_generator.word_num

    loss_function = t.nn.MSELoss(reduction='sum')
    mae_function = t.nn.L1Loss(reduction='sum')

    config = dict()
    config['n_users'] = data_generator.n_users
    config['n_items'] = data_generator.n_items
    config['n_words'] = data_generator.word_num
    model = RGNN(config=config, args=args)
    model = model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.l2_re)
    train_model(args)
