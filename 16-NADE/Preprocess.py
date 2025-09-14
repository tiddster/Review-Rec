import json
from nltk.corpus import stopwords
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from tqdm import tqdm
import random
import numpy as np
import math
import gensim

from config import CONFIG

class Pre():
    def __init__(self, config):
        self.max_len = config.max_len

        self.config = config
        self.path = f"/home/daci3090/data3090/Dataset/RecommenderSystem/Amazon_reviews_data_2014_small/{config.file_name}.json"
        #self.model = gensim.models.Word2Vec.load(config.w2v_path)
        #self.vocab_dict = self.model.wv.key_to_index


    def read_file_1(self):
        '''
        读取数据并做分词、停词、词性还原等操作
        '''
        self.data_list = []
        user_list = []
        item_list = []

        wnl = WordNetLemmatizer()
        punctuations = [',', '.', ':', ';', '?', '(', ')', '[', ']', '&', '!', '*', '@', '#', '$', '%', '\'\'', '\'', '`', '``', '-', '--', '|', '\/']
        with open(self.path, 'r') as file:
            print("---处理并重构数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]
                reviewText = json_data["reviewText"]
                overall = json_data["overall"]
                user_list.append(reivewID)
                item_list.append(asin)

                #对reviewText做分词等预处理
                # 停词（标点）去除
                clean_review = ''.join(word for word in reviewText if word not in punctuations)
                # 分词
                review_words = word_tokenize(clean_review)
                # 词性还原：最终需要的文本数据
                final_words = []
                for cw in review_words:
                    final_words.append(wnl.lemmatize(cw, 'v'))
                
                self.data_list.append({
                    "reviewerID":reivewID,
                    "asin":asin,
                    "reviewWords":final_words,
                    "overall":overall
                })
        
        self.user_set = list(set(user_list))
        self.item_set = list(set(item_list))
    
    def split_dataset(self):
        '''
        8:1:1切分数据集并保存到本地
        '''

        # 需要判断一下验证集和测试集中的用户/物品是否都在训练集里
        def data_correctness(train_datas, val_datas, test_datas, uid="reviewerID", iid="asin"):
            """
            uid = "reviewerID"
            iid = "asin"
            """

            train_users = list(set([data[uid] for data in train_datas]))
            train_item = list(set([data[iid] for data in train_datas]))
            val_users = list(set([data[uid] for data in val_datas]))
            val_item = list(set([data[iid] for data in val_datas]))
            test_users = list(set([data[uid] for data in test_datas]))
            test_item = list(set([data[iid] for data in test_datas]))

            for u in test_users: 
                if u not in train_users: return False
            for u in val_users:
                if u not in train_users: return False
            for i in test_item:
                if i not in train_item: return False
            for i in val_item:
                if i not in train_item: return False
            print("无冷启动问题")
            return True
        
        is_in = True
        while is_in:
            print("---划分并写入数据集---")
            random.shuffle(self.data_list)
            data_len = len(self.data_list)
            train_len = int(data_len * 0.8)
            val_len = int(data_len * 0.1)

            self.train_data_list = self.data_list[:train_len]
            self.val_data_list = self.data_list[train_len:train_len+val_len]
            self.test_data_list = self.data_list[train_len+val_len:]

            is_in = data_correctness(self.train_data_list, self.val_data_list, self.test_data_list)

        with open(f'./Minecode/RSCRec/PreProcess/Dataset/{self.config.file_name}_train_dataset.json', 'w') as write_f:
            for dict in self.train_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')
        
        with open(f'./Minecode/RSCRec/PreProcess/Dataset/{self.config.file_name}_test_dataset.json', 'w') as write_f:
            for dict in self.test_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')

        with open(f'./Minecode/RSCRec/PreProcess/Dataset/{self.config.file_name}_val_dataset.json', 'w') as write_f:
            for dict in self.test_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')

    def integrate_for_same_origin(self):
        '''
        整合一条数据中 用户和物品的所有评论
        asin = item_id
        reviewerID = user_id
        '''
        print("---整合同一个用户和物品的所有评分 组成评分矩阵---")
        self.user_dict = {u:idx for idx, u in enumerate(self.user_set)}
        self.item_dict = {i:idx for idx, i in enumerate(self.item_set)}
        # 整合reivew
        def get_ratings_matrix(data_list):
            R = torch.zeros((len(self.user_set), len(self.item_set)))
            RM = torch.zeros((len(self.user_set), len(self.item_set)))
            for d in data_list:
                r = d['overall']
                u_idx = self.user_dict[d['reviewerID']]
                i_idx = self.item_dict[d['asin']]

                R[u_idx, i_idx] = r
                RM[u_idx, i_idx] = 1
            return R, RM

        self.train_R, self.train_RM = get_ratings_matrix(self.train_data_list)
        self.val_R, self.val_RM = get_ratings_matrix(self.val_data_list)
        self.test_R, self.test_RM = get_ratings_matrix(self.test_data_list)

    #----------------------------------------------------------------------------
    
    def read_file_not_1(self):
        '''
        从已经划分好的数据集中读取
        '''
        self.train_data_list = []
        self.test_data_list = []
        self.val_data_list = []
        user_list = []
        item_list = []

        with open(f'./MineCode/RSCRec/PreProcess/Dataset/{self.config.file_name}_train_dataset.json', 'r') as file:
            print("---读取训练数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]

                user_list.append(reivewID)
                item_list.append(asin)
                self.train_data_list.append(json_data)
        
        with open(f'./MineCode/RSCRec//PreProcess/Dataset/{self.config.file_name}_test_dataset.json', 'r') as file:
            print("---读取测试数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]

                user_list.append(reivewID)
                item_list.append(asin)
                self.test_data_list.append(json_data)
        
        with open(f'./MineCode/RSCRec//PreProcess/Dataset/{self.config.file_name}_val_dataset.json', 'r') as file:
            print("---读取验证数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]

                user_list.append(reivewID)
                item_list.append(asin)
                self.val_data_list.append(json_data)
            
        self.user_set = list(set(user_list))
        self.item_set = list(set(item_list))

        self.data_list = self.train_data_list + self.test_data_list + self.val_data_list
    
    def first_construct(self):
        '''
        第一次读取数据集时就划分训练集和测试集并保存，以便后续使用
        '''
        self.read_file_1()
        self.split_dataset()
        self.integrate_for_same_origin()
    
    def not_first_construct(self):
        '''
        非第一次读取只需要整合评论数据即可
        '''
        self.read_file_not_1()
        self.integrate_for_same_origin()


from torch.utils.data import Dataset, DataLoader
import torch


class AmazonDataset(Dataset):
    def __init__(self, R, RM, user_set, item_set):
        self.R = R
        self.RM = RM

        self.user_set = user_set
        self.item_set = item_set

    def __getitem__(self, index):
        R_line = self.R[index].float()
        RM_line = self.RM[index].float()

        return R_line, RM_line
    
    def __len__(self):
        return len(self.R)

def get_data(config):
    p = Pre(config)
    p.not_first_construct()
    
    config.user_num = len(p.user_set)
    config.item_num = len(p.item_set)

    train_dataset = AmazonDataset(p.train_R, p.train_RM, p.user_set, p.item_set)
    val_dataset = AmazonDataset(p.val_R, p.val_RM, p.user_set, p.item_set)
    test_dataset = AmazonDataset(p.test_R, p.test_RM, p.user_set, p.item_set)

    train_iter = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=96)
    val_iter = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=96)
    test_iter = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=96)

    train_len = len(p.train_data_list)
    val_len = len(p.val_data_list)
    test_len = len(p.test_data_list)

    print(f'数据集加载完毕，共有{len(p.data_list)}条目 用户数：{len(p.user_set)}，物品数：{len(p.item_set)}')
    return train_iter, val_iter, test_iter, train_len, val_len, test_len

