import torch
import random
import numpy as np
import os

class CONFIG():
    def __init__(self):
        self.model = "22-AHAG"
        # 初始化数据集
        # Digital_Music_5:
        # Musical_Instruments_5:
        # Office_Products_5:
        # Yelp_5:
        # Clothing_Shoes_and_Jewelry_5:
        # Cell_Phones_and_Accessories_5: 
        self.file_name = "Office_Products_5"
        self.max_len = 500
        self.glove_path = f"./EmbeddingModels/Glove/glove.6B.300d.txt"
        self.user_num = 0 # 等数据加加载完后初始化
        self.item_num = 0 # 等数据加加载完后初始化
        self.vocab_size = 0 # 等数据加加载完后初始化

        # 初始化显卡
        self.device_id = 4
        self.device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else 'cpu')
        print(f"cuda:{self.device_id}:{torch.cuda.get_device_name()}")

        # 初始化预测层模型
        self.prediction_layer = "NFM"

        # 训练参数
        self.batch_size = 128
        self.lr = 1e-3
        self.weight_decay = 1e-3

        # 模型参数
        self.dim_V = 20
        self.num_heads = 4
        self.n_latent = 16
        self.embedding_dim = 300
        self.input_channel = 1
        self.filters_num = 300
        self.kernel_size = 3
        self.dropout = 0.2

        #其他参数
        self.eps = 1e-6
        self.model_name = f"{self.model}-{self.file_name}"
        print(self.model_name)
        #self.model_path = f"./{self.model}/Saved Models/{self.model_name}.pt"

        self.set_seed()
    
    def set_seed(self, seed=2024):
        #  下面两个常规设置了，用来np和random的话要设置 
        # np.random.seed(seed) 
        # random.seed(seed)
        # os.environ['PYTHONHASHSEED'] = str(seed)  # 禁止hash随机化
        
        # torch.cuda.manual_seed(seed)
        # torch.cuda.manual_seed_all(seed) # 多GPU训练需要设置这个
        # torch.manual_seed(seed)
        
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:8"
        torch.use_deterministic_algorithms(False) # 一些操作使用了原子操作，不是确定性算法，不能保证可复现，设置这个禁用原子操作，保证使用确定性算法
        torch.backends.cudnn.deterministic = False  # 确保每次返回的卷积算法是确定的
        torch.backends.cudnn.benchmark = True  # 与上面一条代码配套使用，True的话会自动寻找最适合当前配置的高效算法，来达到优化运行效率的问题。False保证实验结果可复现。