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
    
    path = f"/home/daci3090/data3090/PersonalFile/dengceyu//RecommendationSystem/{config.model}/Results/{config.model_name} {now_time}.txt"
    #--------------title----------------
    log = ""
    log += "==========================================================================================\n"
    log += f"{config.model_name:70s} {now_time}\n"
    log += "==========================================================================================\n"
    log += result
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