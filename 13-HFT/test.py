import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
import math

import os
print(os.getcwd())
os.chdir(f"/home/daci3090/data3090/PersonalFile/dengceyu/")

from config import CONFIG
from Preprocess import get_data
from model import HFT

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import init_gpu_data, test_log

if __name__ == '__main__':
    # 模型配置初始化
    config = CONFIG()
    config.is_test = True
    model_name = config.model_name

    _, _, test_iter  = get_data(config)
    # 读取模型并打印参数信息
    model = HFT(config)
    model = model.cuda(device=config.device_id)
    model_state_dict = torch.load(config.model_path)
    model.load_state_dict(model_state_dict)

    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'该model参数总量: {total_num}   可训练参数总量: {trainable_num}')

    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    CosineLR_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=0)

    # 有了验证集 测试集只需要测试一次
    # --------------------------测试----------------------------------------
    model.eval()
    total_num = 0
    test_mse_loss, test_rmse_loss, test_mae_loss = 0.0, 0.0, 0.0
    for data in tqdm(test_iter): 
        item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid = data
        item_topic_word_idx, item_topic_word_dis, topic_dis = \
                item_topic_word_idx.cuda(device=config.device_id), item_topic_word_dis.cuda(device=config.device_id), topic_dis.cuda(device=config.device_id)
        overall = torch.tensor(overall, dtype=torch.float).cuda(device=config.device_id)
        uid, iid = uid.cuda(device=config.device_id), iid.cuda(device=config.device_id)
        output = model.predict(uid, iid)

        mse_loss = mse_criterion(output, overall)
        rmse_loss = torch.sqrt(mse_loss)
        mae_loss = mae_criterion(output, overall)

        batch_size = overall.shape[0]
        total_num += batch_size
        # 先还原为和的形式，最后再做平均
        test_mse_loss += mse_loss.item() * batch_size
        test_rmse_loss += mse_loss.item() * batch_size
        test_mae_loss += mae_loss.item() * batch_size

    test_mse_loss = test_mse_loss / total_num
    test_rmse_loss = math.sqrt(test_rmse_loss / total_num)
    test_mae_loss = test_mae_loss / total_num

    result = (test_mse_loss, test_rmse_loss, test_mae_loss)
    
    test_log(config, model, result, (item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid))
    print(config.model_name)
    print(f"| test_mse_loss:{test_mse_loss:.4f}, test_rmse_loss:{test_rmse_loss:.4f}, test_mae_loss:{test_mae_loss:.4f} |")