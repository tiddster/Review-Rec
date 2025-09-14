import torch

class CONFIG():
    def __init__(self):
        self.model = "13-HFT"
        # 初始化数据集
        # Digital_Music_5
        # Musical_Instruments_5
        # Office_Products_5
        # Video_Games_5
        # Yelp_5
        # Clothing_Shoes_and_Jewelry_5
        # Cell_Phones_and_Accessories_5
        self.file_name = "Yelp_5"
        self.lda_path = f'./13-HFT//LDA//{self.file_name}_LDA_topic.model'
        self.user_num = 0 # 等数据加加载完后初始化
        self.item_num = 0 # 等数据加加载完后初始化
        self.vocab_size = 0 # 等数据加加载完后初始化
        self.max_len = 200

        self.is_test = True

        # 初始化显卡
        self.device_id = 9
        self.device = torch.device(f"cuda:{self.device_id}" if torch.cuda.is_available() else 'cpu')
        print(f"cuda:{self.device_id}:{torch.cuda.get_device_name()}")

        # 训练参数
        self.batch_size = 100
        self.lr = 1e-3
        self.weight_decay = 1e-3

        # 模型参数
        self.K = 10
        
        self.lam_u = 0.01
        self.lam_v = 0.01
        self.lam_t = 0.01

        #其他参数
        self.eps = 1e-6
        self.model_name = f"{self.model}-{self.file_name}"
        print(self.model_name)
        self.model_path = f"./{self.model}/Saved Model/{self.model_name}.pt"
