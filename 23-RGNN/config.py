import torch

class CONFIG():
    def __init__(self):
        self.model = "23-RGNN"
        # 初始化数据集
        # Digital_Music_5
        # Musical_Instruments_5
        # Office_Products_5
        # Video_Games_5
        # Yelp_5
        # Clothing_Shoes_and_Jewelry_5
        # Cell_Phones_and_Accessories_5
        self.file_name = "Musical_Instruments_5"
        self.user_num = 0 # 等数据加加载完后初始化
        self.item_num = 0 # 等数据加加载完后初始化
        self.vocab_size = 0 # 等数据加加载完后初始化
        #self.max_len = 200

        # 初始化显卡
        self.device_id = 7
        self.device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else 'cpu')
        print(f"cuda:{self.device_id}:{torch.cuda.get_device_name()}")

        # 训练参数
        self.batch_size = 100
        self.lr = 1e-3
        self.l2_re = 0.01
        self.weight_decay = 1e-3
        self.dropout = 0.2

        # 模型参数
        self.num_layers = 2
        self.dim = 100
        self.word_dim = 16
        self.hidd_dim = 8
        self.factors = 8

        #其他参数
        self.eps = 1e-6
        self.model_name = f"{self.model}-{self.file_name}-pt25"
