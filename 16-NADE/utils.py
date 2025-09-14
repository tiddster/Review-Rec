import time
from pandas import DataFrame
import pandas as pd
from torchinfo import summary


"""
储存成log形式
"""
def test_log(config, model, result, data):
    #---------------------设计log的内容---------------------------
    #---------time&result-----------
    now_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    
    path = f"./RecommendationSystem/{config.model}/Results/{config.file_name}/{config.model_name} {now_time}.txt"
    #--------------title----------------
    log = ""
    log += "==========================================================================================\n"
    log += f"{config.model_name:70s} {now_time}\n"
    log += "==========================================================================================\n"
    log += result + "\n"
    #-------------------config---------------------
    log += "==========================================================================================\n"
    log += "CONFIG                VALUE\n"
    log += "==========================================================================================\n"
    for item in vars(config).items():
        log += f"{str(item[0]):22s}{str(item[1])}\n"
    #-------------------summary--------------------
    model_sumy = summary(model, input_data=(data))
    model_sumy = str(model_sumy)
    log += model_sumy
    
    #-------------------------输出到文件-------------------------------
    with open(path, 'w') as file:
        file.write(log)


# 保存实验数据
def save_in_excel(config, epoch, 
                  train_mse_loss, train_rmse_loss, train_mae_loss, 
                  val_mse_loss, min_val_mse,
                  val_rmse_loss, min_val_rmse,
                  val_mae_loss, min_val_mae):
    
    excel_path = f"./MineCode/{config.model}/Results/{config.file_name}/{config.model_name}.xlsx"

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