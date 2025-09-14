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
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

from config import CONFIG
from Preprocess import get_data
from model import ConvMF

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import init_gpu_data, test_log

# 保存实验数据
def save_in_excel(epoch, model_name, 
                  train_mse_loss, train_rmse_loss, train_mae_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae):
    
    excel_path = f"./{config.model}/Results/{model_name}.xlsx"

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

if __name__ == '__main__':
    # 模型配置初始化
    config = CONFIG()
    model_name = config.model_name

    train_iter, val_iter, _  = get_data(config)
    # 多卡训练或者单卡训练
    ConvMF = ConvMF(config)
    ConvMF = ConvMF.cuda(device=config.device_id)

    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer_ConvMF = optim.Adam(ConvMF.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # 训练模型
    min_mse, min_rmse, min_mae = 9999, 9999, 9999
    min_val_mse, min_val_rmse, min_val_mae = 9999,9999,9999
    epoch_num = 1

    # 自停条件：当test_rmse_loss连续不下降50次
    self_stop = 0

    while True:
        result = ""
        #-------------------------PMF部分训练------------------------------------
        ConvMF.train()
        PMF_loss = 0.0
        total_num = 0
        for data in tqdm(train_iter):
            #---------------------------------------------------------------------
            user_doc, item_doc, _, use_r_masks, overall, uid, iid = init_gpu_data(config, data)
            #---------------------------------------------------------------------
            loss = ConvMF(item_doc, overall, uid, iid)
            loss = torch.mean(loss, dim=0) 

            optimizer_ConvMF.zero_grad()
            loss.backward()
            optimizer_ConvMF.step()

            batch_size = overall.shape[0]
            total_num += batch_size
            PMF_loss += loss.item() * batch_size
        train_loss = PMF_loss / total_num
        result += f"{epoch_num} --->\n"
        result += f"| train_loss:{train_loss:.4f} | \n"

        #------------------------CNN部分训练---------------------------------------
        ConvMF.train()
        train_mse_loss, train_rmse_loss, train_mae_loss = 0.0, 0.0, 0.0
        total_num = 0
        for data in tqdm(train_iter):
            _, _, _, _, overall, _, _ = data
            overall = torch.tensor(overall, dtype=torch.float).cuda(device=config.device_id)
            output = ConvMF.predict(data)

            mse_loss = mse_criterion(output, overall) + 1e-6
            rmse_loss = torch.sqrt(mse_loss)
            mae_loss = mae_criterion(output, overall)

            optimizer_ConvMF.zero_grad()
            rmse_loss.backward()
            optimizer_ConvMF.step()

            batch_size = overall.shape[0]
            total_num += batch_size
            # 先还原为和的形式，最后再做平均
            train_mse_loss += mse_loss.item() * batch_size
            train_rmse_loss += mse_loss.item() * batch_size
            train_mae_loss += mae_loss.item() * batch_size
            #print(train_total_loss)
        train_mse_loss = train_mse_loss / total_num
        train_rmse_loss = math.sqrt(train_rmse_loss / total_num)
        train_mae_loss = train_mae_loss / total_num
        result += f"| train_mse_loss:{train_mse_loss:.4f}, train_rmse_loss:{train_rmse_loss:.4f}, train_mae_loss:{train_mae_loss:.4f} | \n"

        # --------------------------验证------------------------------------
        ConvMF.eval()
        total_num = 0
        val_mse_loss, val_rmse_loss, val_mae_loss = 0.0, 0.0, 0.0
        for data in tqdm(val_iter): 
            _, _, _, _, overall, _, _ = data
            overall = torch.tensor(overall, dtype=torch.float).to(config.device)
            output = ConvMF.predict(data)

            mse_loss = mse_criterion(output, overall)
            rmse_loss = torch.sqrt(mse_loss)
            mae_loss = mae_criterion(output, overall)

            batch_size = overall.shape[0]
            total_num += batch_size
            # 先还原为和的形式，最后再做平均
            val_mse_loss += mse_loss.item() * batch_size
            val_rmse_loss += mse_loss.item() * batch_size
            val_mae_loss += mae_loss.item() * batch_size
        val_mse_loss = val_mse_loss / total_num
        val_rmse_loss = math.sqrt(val_rmse_loss / total_num)
        val_mae_loss = val_mae_loss / total_num
        min_val_mse = min(val_mse_loss, min_val_mse)
        min_val_rmse = min(val_rmse_loss, min_val_rmse)
        min_val_mae = min(val_mae_loss, min_val_mae)
        
        result += f"| val_mse_loss:{val_mse_loss:.4f}, min_val_mse:{min_val_mse:.4f} |\n"
        result += f"| val_rmse_loss:{val_rmse_loss:.4f}, min_val_rmse:{min_val_rmse:.4f} |\n"
        result += f"| val_mae_loss:{val_mae_loss:.4f}, min_val_mae:{min_val_mae:.4f} |\n"

        #-----------------------------------------------------------------------------
        save_in_excel(epoch_num, model_name, 
                  train_mse_loss, train_rmse_loss, train_mae_loss, 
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
        
        if self_stop == 10 \
        or torch.isnan(torch.tensor(train_rmse_loss)) \
        or torch.isnan(torch.tensor(train_mae_loss)) \
        or torch.isnan(torch.tensor(train_mse_loss)) \
        or epoch_num == 500:
            break
    
    #---------------------保存模型---------------------------
    torch.save(ConvMF.state_dict(), config.model_path)