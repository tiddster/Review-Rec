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
from model import HFT

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import init_gpu_data, test_log


# 保存实验数据
def save_in_excel(epoch, model_name, 
                  train_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae):
    
    excel_path = f"./{config.model}/Results/{model_name}.xlsx"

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
    #-------------------测试---------------------------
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

if __name__ == '__main__':
    # 模型配置初始化
    config = CONFIG()
    config.is_test = False
    model_name = config.model_name

    train_iter, val_iter, test_iter  = get_data(config)
    # 多卡训练或者单卡训练
    model = HFT(config)
    model = model.cuda(device=config.device_id)
    mse_criterion = nn.MSELoss()
    mae_criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr)
    optimizer_p = optim.SGD(model.parameters(), lr=config.lr)
    #CosineLR_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=0)

    # 训练模型
    min_mse, min_rmse, min_mae = 9999, 9999, 9999
    min_val_mse, min_val_rmse, min_val_mae = 9999,9999,9999
    epoch_num = 1

    # 自停条件：当test_rmse_loss连续不下降50次
    self_stop = 0

    while True:
        result = ""
        # ------------------------训练---------------------------------------
        model.train()
        train_loss = 0.0
        total_num = 0
        for data in tqdm(train_iter):
            item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid = data
            item_topic_word_idx, item_topic_word_dis, topic_dis = \
                item_topic_word_idx.cuda(device=config.device_id), item_topic_word_dis.cuda(device=config.device_id), topic_dis.cuda(device=config.device_id)
            overall = torch.tensor(overall, dtype=torch.float).cuda(device=config.device_id)
            uid, iid = uid.cuda(device=config.device_id), iid.cuda(device=config.device_id)
            loss = model(item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid)
            loss = torch.mean(loss, dim=0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            #CosineLR_scheduler.step()

            batch_size = overall.shape[0]
            total_num += batch_size
            # 先还原为和的形式，最后再做平均
            train_loss += loss.item() * batch_size
            #print(train_total_loss)
        train_loss = train_loss / total_num
        result += f"{epoch_num} --->\n"
        result += f"| train_loss:{train_loss:.4f} | \n"

        #-----------------MF部分训练-----------------------
        model.train()
        train_mse_loss, train_rmse_loss, train_mae_loss = 0.0, 0.0, 0.0
        total_num = 0
        for data in tqdm(train_iter):
            item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid = data
            item_topic_word_idx, item_topic_word_dis, topic_dis = \
                item_topic_word_idx.cuda(device=config.device_id), item_topic_word_dis.cuda(device=config.device_id), topic_dis.cuda(device=config.device_id)
            overall = torch.tensor(overall, dtype=torch.float).cuda(device=config.device_id)
            uid, iid = uid.cuda(device=config.device_id), iid.cuda(device=config.device_id)
            output = model.predict(uid, iid)

            mse_loss = mse_criterion(output, overall) + 1e-6
            rmse_loss = torch.sqrt(mse_loss)
            mae_loss = mae_criterion(output, overall)

            optimizer_p.zero_grad()
            rmse_loss.backward()
            optimizer_p.step()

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
        model.eval()
        total_num = 0
        val_mse_loss, val_rmse_loss, val_mae_loss = 0.0, 0.0, 0.0
        for data in tqdm(val_iter): 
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
        or epoch_num == 2500:
            break

        if epoch_num % 40 == 0:
            test_model()
    
        #---------------------保存模型---------------------------
        torch.save(model.state_dict(), config.model_path)
    test_model()