import torch
import random
import numpy as np

class CONFIG():
    def __init__(self):
        self.model = "17-DeepCoNN"
        # 初始化数据集
        # Digital_Music_5:
        # Musical_Instruments_5:
        # Office_Products_5:
        # Yelp_5:
        # Clothing_Shoes_and_Jewelry_5:
        # Cell_Phones_and_Accessories_5: 
        self.file_name = "Clothing_Shoes_and_Jewelry"
        self.max_len = 200 if self.file_name in ["Musical_Instruments_5", "Office_Products_5", "Digital_Music_5"] else 500
        #self.w2v_path = f"./EmbeddingModels/Models/Word2Vec/{self.file_name}_Word2Vec.model"
        self.w2v_path = f"/home/daci3090/data3090/PersonalFile/dengceyu/EmbeddingModels/Word2Vec/GoogleNews-vectors-negative300.bin.gz"
        self.user_num = 0 # 等数据加加载完后初始化
        self.item_num = 0 # 等数据加加载完后初始化
        self.vocab_size = 0 # 等数据加加载完后初始化
        self.w2v = None # 等数据加加载完后初始化

        # 初始化显卡
        self.device_id = 6
        self.device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else 'cpu')
        print(f"cuda:{self.device_id}:{torch.cuda.get_device_name()}")

        # 初始化预测层模型
        self.prediction_layer = "FM"

        # 训练参数
        self.batch_size = 100
        self.lr = 1e-3
        self.weight_decay = 1e-3

        # 模型参数
        self.dim_V = 8

        self.word_dim = 300

        self.input_channel = 1
        self.filters_num = 300
        self.fc_dim = 100
        self.kernel_size = 3
        self.drop_out = 0.2

        #其他参数
        self.eps = 1e-6
        self.model_name = f"{self.model}-{self.file_name}-LS"
        print(self.model_name)
        self.model_path = f"./{self.model}/Saved Models/{self.model_name}.pt"

        #self.seed_everything()
    
    def seed_everything(self, seed=2024):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
