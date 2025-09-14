import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DataParallel as DP

torch.autograd.set_detect_anomaly(True)

from tqdm import tqdm
import math
from pandas import DataFrame
import pandas as pd

import os
print(os.getcwd())
os.chdir(f"/home/daci3090/data3090/PersonalFile/dengceyu/")

from config import CONFIG
from Preprocess import get_data
from model import NADE

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import test_log

# 保存实验数据
def save_in_excel(epoch, model_name, 
                  train_mse_loss, train_rmse_loss, train_mae_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae):
    
    excel_path = f"./RecommendationSystem/{config.model}/Results/{model_name}.xlsx"

    train_mse_loss = format(train_mse_loss, '.4f')
    train_rmse_loss = format(train_rmse_loss, '.4f')
    train_mae_loss = format(train_mae_loss, '.4f')

    val_mse_loss = format(val_mse_loss, '.4f')
    min_val_mse = format(min_val_mse, '.4f')
    val_rmse_loss = format(val_rmse_loss, '.4f')
    min_val_rmse = format(min_val_rmse, '.4f')
    val_mae_loss = format(val_mae_loss, '.4f')
    min_val_mae = format(min_val_mae, '.4f')

    if epoch == 1:
        data = {'train_mse_loss':[train_mse_loss], 'train_rmse_loss': [train_rmse_loss], 'train_mae_loss':[train_mae_loss], \
                'val_mse_loss':[val_mse_loss], 'min_val_mse':[min_val_mse], \
                'val_rmse_loss': [val_rmse_loss],'min_val_rmse': [min_val_rmse],\
                'val_mae_loss': [val_mae_loss],'min_val_mae': [min_val_mae]}
        df = DataFrame(data)
        df.to_excel(excel_path, index=False)
    else:
        df = pd.read_excel(excel_path)
        df.loc[epoch+1] = [train_mse_loss, train_rmse_loss, train_mae_loss, 
                  val_mse_loss, min_val_mse, 
                  val_rmse_loss, min_val_rmse, 
                  val_mae_loss, min_val_mae]
        DataFrame(df).to_excel(excel_path, sheet_name='Sheet1', index=False, header=True)

# 训练模型
def train_model():
    # ------------------------训练---------------------------------------
    model.train()
    train_mse_loss, train_rmse_loss, train_mae_loss = 0.0, 0.0, 0.0
    total_num = 0
    for data in tqdm(train_iter):
        #---------------------------------------------------------------------
        R, RM = data
        R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
        RM = RM.cuda(device=config.device_id)
        #---------------------------------------------------------------------
        output = model(R, RM)

        mse_loss = mse_criterion(output, R)
        mae_loss = mae_criterion(output, R)

        optimizer.zero_grad()
        mse_loss.backward()
        optimizer.step()

        train_mse_loss += mse_loss.item()
        train_rmse_loss += mse_loss.item()
        train_mae_loss += mae_loss.item()
        #print(train_total_loss)
    train_mse_loss = train_mse_loss / train_len
    train_rmse_loss = math.sqrt(train_rmse_loss / train_len)
    train_mae_loss = train_mae_loss / train_len

    return train_mse_loss, train_rmse_loss, train_mae_loss

#验证模型
def val_model():
    # --------------------------验证------------------------------------
    model.eval()
    total_num = 0
    val_mse_loss, val_rmse_loss, val_mae_loss = 0.0, 0.0, 0.0
    #last_val_mse, last_val_rmse, last_val_mae = 9999, 9999, 9999
    for data in tqdm(val_iter): 
        #---------------------------------------------------------------------
        R, RM = data
        R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
        RM = RM.cuda(device=config.device_id)
        #---------------------------------------------------------------------
        output = model(R, RM)

        mse_loss = mse_criterion(output, R)
        mae_loss = mae_criterion(output, R)

        val_mse_loss += mse_loss.item()
        val_rmse_loss += mse_loss.item()
        val_mae_loss += mae_loss.item()
    val_mse_loss = val_mse_loss / val_len
    val_rmse_loss = math.sqrt(val_rmse_loss / val_len)
    val_mae_loss = val_mae_loss / val_len
    return val_mse_loss, val_rmse_loss, val_mae_loss

#测试模型
def test_model():
    #--------------------------测试--------------------------------------
    model.eval()
    total_num = 0
    test_mse_loss, test_rmse_loss, test_mae_loss = 0.0, 0.0, 0.0
    for data in tqdm(test_iter): 
        #---------------------------------------------------------------------
        R, RM = data
        R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
        RM = RM.cuda(device=config.device_id)
        #---------------------------------------------------------------------
        output = model(R, RM)

        mse_loss = mse_criterion(output, R)
        mae_loss = mae_criterion(output, R)

        test_mse_loss += mse_loss.item()
        test_rmse_loss += mse_loss.item()
        test_mae_loss += mae_loss.item()

    test_mse_loss = test_mse_loss / test_len
    test_rmse_loss = math.sqrt(test_rmse_loss / test_len)
    test_mae_loss = test_mae_loss / test_len
        
    result = (test_mse_loss, test_rmse_loss, test_mae_loss)

    test_log(config, model, result, (R, RM))
    print(config.model_name)
    print(f"| test_mse_loss:{test_mse_loss:.4f}, test_rmse_loss:{test_rmse_loss:.4f}, test_mae_loss:{test_mae_loss:.4f} |")

if __name__ == '__main__':
    # 模型配置初始化
    config = CONFIG()
    model_name = config.model_name

    train_iter, val_iter, test_iter, train_len, val_len, test_len = get_data(config)

    model = NADE(config)
    model = model.cuda(device=config.device_id)
    mse_criterion = nn.MSELoss(reduction="sum")
    mae_criterion = nn.L1Loss(reduction="sum")
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # 训练模型
    min_val_mse, min_val_rmse, min_val_mae = 9999,9999,9999
    epoch_num = 1

    # 自停条件：当test_rmse_loss连续不下降50次
    self_stop = 0

    while True:
        result = ""
        result += f"{epoch_num} --->\n"

        #--------------------------------------------------------------
        train_mse_loss, train_rmse_loss, train_mae_loss = train_model()
        #--------------------------------------------------------------
        result += f"| train_mse_loss:{train_mse_loss:.4f}, train_rmse_loss:{train_rmse_loss:.4f}, train_mae_loss:{train_mae_loss:.4f} | \n"

        #--------------------------------------------------------------
        val_mse_loss, val_rmse_loss, val_mae_loss = val_model()
        #--------------------------------------------------------------
        min_val_mse = min(val_mse_loss, min_val_mse)
        min_val_rmse = min(val_rmse_loss, min_val_rmse)
        min_val_mae = min(val_mae_loss, min_val_mae)      
        result += f"| val_mse_loss:{val_mse_loss:.4f}, min_val_mse:{min_val_mse:.4f} |\n"
        result += f"| val_rmse_loss:{val_rmse_loss:.4f}, min_val_rmse:{min_val_rmse:.4f} |\n"
        result += f"| val_mae_loss:{val_mae_loss:.4f}, min_val_mae:{min_val_mae:.4f} |\n"

        #-------------------------保存数据-------------------------------
        save_in_excel(epoch_num, model_name, 
                  train_mse_loss, train_rmse_loss, train_mae_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae)
        epoch_num += 1

        # ----------------------自停判断--------------------------------
        if min_val_rmse < val_rmse_loss \
        and min_val_mae < val_mae_loss \
        and min_val_mse < val_mse_loss:
            self_stop += 1
        else:
            self_stop = 0
        
        result += f"| self_stop:{self_stop} |"
        print(config.device_id, config.model_name)
        print(result)
        
        if self_stop == 5:
            break
    
    test_model()
    #---------------------保存模型---------------------------
    #ssstorch.save(model.state_dict(), config.model_path)