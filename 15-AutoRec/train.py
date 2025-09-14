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
from model import AutoRec

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import test_log

# 保存实验数据
def save_in_excel(epoch, model_name, 
                  train_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae):
    
    excel_path = f"./RecommendationSystem/{config.model}/Results/{model_name}.xlsx"

    train_loss = format(train_loss, '.4f')

    val_mse_loss = format(val_mse_loss, '.4f')
    min_val_mse = format(min_val_mse, '.4f')
    val_rmse_loss = format(val_rmse_loss, '.4f')
    min_val_rmse = format(min_val_rmse, '.4f')
    val_mae_loss = format(val_mae_loss, '.4f')
    min_val_mae = format(min_val_mae, '.4f')

    if epoch == 1:
        data = {'train_mse_loss':[train_loss], \
                'val_mse_loss':[val_mse_loss], 'min_val_mse':[min_val_mse], \
                'val_rmse_loss': [val_rmse_loss],'min_val_rmse': [min_val_rmse],\
                'val_mae_loss': [val_mae_loss],'min_val_mae': [min_val_mae]}
        df = DataFrame(data)
        df.to_excel(excel_path, index=False)
    else:
        df = pd.read_excel(excel_path)
        df.loc[epoch+1] = [train_loss, 
                  val_mse_loss, min_val_mse, 
                  val_rmse_loss, min_val_rmse, 
                  val_mae_loss, min_val_mae]
        DataFrame(df).to_excel(excel_path, sheet_name='Sheet1', index=False, header=True)

def test_model():
    # --------------------------测试----------------------------------------
    model.eval()
    total_num = 0
    test_mse_loss, test_rmse_loss, test_mae_loss = 0.0, 0.0, 0.0
    for data in tqdm(test_iter): 
        R, RM = data
        R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
        RM = RM.cuda(device=config.device_id)
        output = model.predict(R, RM)

        mse_loss = mse_criterion(output, R)
        #rmse_loss = torch.sqrt(mse_loss)
        mae_loss = mae_criterion(output, R)

        # 先还原为和的形式，最后再做平均
        test_mse_loss += mse_loss.item()
        test_rmse_loss += mse_loss.item()
        test_mae_loss += mae_loss.item()

    test_mse_loss = test_mse_loss / test_len
    test_rmse_loss = math.sqrt(test_rmse_loss / test_len)
    test_mae_loss = test_mae_loss / test_len
    
    result = f"| test_mse_loss:{test_mse_loss:.4f}, test_rmse_loss:{test_rmse_loss:.4f}, test_mae_loss:{test_mae_loss:.4f} |"
    
    test_log(config, model, result, (R, RM))
    print(config.model_name)
    print(f"| test_mse_loss:{test_mse_loss:.4f}, test_rmse_loss:{test_rmse_loss:.4f}, test_mae_loss:{test_mae_loss:.4f} |")

if __name__ == '__main__':
    # 模型配置初始化
    config = CONFIG()
    model_name = config.model_name

    train_iter, val_iter, test_iter, train_len, val_len, test_len = get_data(config)
    # 多卡训练或者单卡训练
    model = AutoRec(config)
    model = model.cuda(device=config.device_id)
    mse_criterion = nn.MSELoss(reduction='sum')
    mae_criterion = nn.L1Loss(reduction='sum')
    optimizer = optim.Adam(model.parameters(), lr=config.lr)

    # 训练模型
    min_mse, min_rmse, min_mae = 9999, 9999, 9999
    min_val_mse, min_val_rmse, min_val_mae = 9999,9999,9999
    epoch_num = 1

    self_stop = 0

    while True:
        result = ""
        # ------------------------训练---------------------------------------
        model.train()
        train_loss = 0.0
        total_num = 0
        for data in tqdm(train_iter):
            R, RM = data
            R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
            RM = RM.cuda(device=config.device_id)
            loss = model(R, RM).squeeze(0)
            loss = torch.mean(loss)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = R.shape[0]
            total_num += batch_size
            #print(train_total_loss)
            train_loss += loss.item()
        
        train_loss = train_loss / train_len
        result += f"{epoch_num} --->\n"
        result += f"| train_loss:{train_loss:.4f} | \n"

        # --------------------------验证------------------------------------
        model.eval()
        total_num = 0
        val_mse_loss, val_rmse_loss, val_mae_loss = 0.0, 0.0, 0.0
        for data in tqdm(val_iter): 
            R, RM = data
            R = torch.tensor(R, dtype=torch.float).cuda(device=config.device_id)
            RM = RM.cuda(device=config.device_id)
            output = model.predict(R, RM)

            mse_loss = mse_criterion(output, R)
            rmse_loss = torch.sqrt(mse_loss)
            mae_loss = mae_criterion(output, R)

            batch_size = R.shape[0]
            # 先还原为和的形式，最后再做平均
            val_mse_loss += mse_loss.item()
            val_rmse_loss += mse_loss.item()
            val_mae_loss += mae_loss.item()
        val_mse_loss = val_mse_loss / val_len
        val_rmse_loss = math.sqrt(val_rmse_loss / val_len)
        val_mae_loss = val_mae_loss / val_len
        min_val_mse = min(val_mse_loss, min_val_mse)
        min_val_rmse = min(val_rmse_loss, min_val_rmse)
        min_val_mae = min(val_mae_loss, min_val_mae)
        
        result += f"| val_mse_loss:{val_mse_loss:.4f}, min_val_mse:{min_val_mse:.4f} |\n"
        result += f"| val_rmse_loss:{val_rmse_loss:.4f}, min_val_rmse:{min_val_rmse:.4f} |\n"
        result += f"| val_mae_loss:{val_mae_loss:.4f}, min_val_mae:{min_val_mae:.4f} |\n"

        #-----------------------------------------------------------------------------
        save_in_excel(epoch_num, model_name, 
                  train_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae)
        epoch_num += 1

        # 自停比较
        if min_val_rmse < val_rmse_loss \
        and min_val_mae < val_mae_loss \
        and min_val_mse < val_mse_loss:
            self_stop += 1
        else:
            self_stop = 0
        
        result += f"| self_stop:{self_stop} |"
        print(config.device_id, config.model_name)
        print(result)
        
        if self_stop == 5 \
        or torch.isnan(torch.tensor(train_loss)) \
        or epoch_num == 1500:
            break
    
        #---------------------保存模型---------------------------
        #torch.save(model.state_dict(), config.model_path)

    test_model()