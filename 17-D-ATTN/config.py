import torch
import random
import numpy as np

class CONFIG():
    def __init__(self):
        self.model = "17-D-ATTN"
        # 初始化数据集
        # Digital_Music_5
        # Musical_Instruments_5
        # Office_Products_5
        # Video_Games_5
        self.file_name = "Musical_Instruments_5"
        self.glove_path = f"./Models/Glove/glove.6B.300d.txt"
        self.glove_w2v = None
        self.user_num = 0 # 等数据加加载完后初始化
        self.item_num = 0 # 等数据加加载完后初始化
        self.vocab_size = 0 # 等数据加加载完后初始化
        self.doc_len = 200

        # 初始化显卡
        self.device_id = 0
        self.device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else 'cpu')
        print(f"cuda:{self.device_id}:{torch.cuda.get_device_name()}")

        # 初始化预测层模型
        self.prediction_layer = "DOT"

        # 训练参数
        self.batch_size = 16
        self.lr = 1e-3
        self.weight_decay = 1e-3

        # 模型参数
        self.dim_V = 20

        self.hidden_size = 100
        self.n_latent = 50
        self.word_dim = 100

        self.input_channel = 1
        self.filters_num = 100
        self.kernel_size = 5
        self.drop_out = 0.5

        #其他参数
        self.eps = 1e-6
        self.model_name = f"{self.model}-{self.file_name}"
        print(self.model_name)
        self.model_path = f"./{self.model}/Saved Models/{self.model_name}.pt"
