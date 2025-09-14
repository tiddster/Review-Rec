import json
from nltk.corpus import stopwords
from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer
from gensim.models import ldamodel
from gensim import corpora
from tqdm import tqdm
import random
import numpy as np

from config import CONFIG

class Pre():
    def __init__(self, config):
        self.max_len = config.max_len
        self.num_topic = config.K

        self.config = config
        self.path = f"/home/daci3090/data3090/Dataset/RecommenderSystem/Amazon_reviews_data_2014_small/{config.file_name}.json"
        self.lda_path = config.lda_path

        self.lda_model = None
        self.lda_dict = None


    def read_file_1(self):
        '''
        读取数据并做分词、停词、词性还原等操作
        '''
        self.data_list = []
        user_list = []
        item_list = []

        wnl = WordNetLemmatizer()
        punctuations = [',', '.', ':', ';', '?', '(', ')', '[', ']', '&', '!', '*', '@', '#', '$', '%', '\'\'', '\'', '`', '``', '-', '--', '|', '/']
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

        with open(f'./RSCRec/PreProcess/Dataset/{self.config.file_name}_train_dataset.json', 'w') as write_f:
            for dict in self.train_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')
        
        with open(f'./RSCRec/PreProcess/Dataset/{self.config.file_name}_test_dataset.json', 'w') as write_f:
            for dict in self.test_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')

        with open(f'./RSCRec/PreProcess/Dataset/{self.config.file_name}_val_dataset.json', 'w') as write_f:
            for dict in self.test_data_list:
                json_str = json.dumps(dict)
                write_f.write(json_str)
                write_f.write('\n')

    def train_lda(self):
        '''
        整合一条数据中 用户和物品的所有评论
        asin = item_id
        reviewerID = user_id
        '''
        print("---训练LDA---")
        # 整合reivew
        #--------------------训练LDA------------------------
        if not self.config.is_test:
            item_review_all_in_text = {item_id: [] for item_id in self.item_set}
            corpus_list = []
            for data in tqdm(self.data_list):
                reivewID = data["reviewerID"]
                asin = data["asin"]
                reviewWords = data["reviewWords"]

                item_review_all_in_text[asin].extend(reviewWords)
            for value in item_review_all_in_text.values():
                corpus_list.append(value)
            
            self.lda_dict = corpora.Dictionary(corpus_list)
            corpus = [self.lda_dict.doc2bow(text) for text in corpus_list]
    
            self.lda_model = ldamodel.LdaModel(corpus=corpus, id2word=self.lda_dict, chunksize=10000, num_topics=self.num_topic)
            self.lda_model.save(self.lda_path)
        else:
            self.lda_model = ldamodel.LdaModel.load(self.lda_path)
            self.lda_dict = self.lda_model.id2word

        all_words = []
        topic_word_list = []
        topic_word_probs = []
        for idx, topic in self.lda_model.print_topics(-1):
            p_ws = topic.replace("\"","").replace(" ","").split("+")
            ps = []
            ws = []
            for p_w in p_ws:
                prob, word = p_w.split("*")
                ps.append(float(prob))
                ws.append(word)
                all_words += ws
            topic_word_list.append(ws)
            topic_word_probs.append(ps)

        self.topic_word_dict = {}
        for i, word in enumerate(list(set(all_words))):
            self.topic_word_dict.update({word:i})
        
        topic_word_idxs = []
        for word_list in topic_word_list:
            word_idxs = []
            for word in word_list:
                word_idxs.append(self.topic_word_dict[word])
            topic_word_idxs.append(word_idxs)

        #----------------------id化并找主题--------------------------------
        print("---查找LDA主题---")
        item_review_all = {item_id: [] for item_id in self.item_set}
        user_review_all = {user_id: [] for user_id in self.user_set}
        self.item_topic_dict = {item_id: {"word_idx": topic_word_idxs, "word_prob": topic_word_probs, "topic_prob": []} for item_id in self.item_set}
        self.user_review_dict = {user_id: {"word_idx": [], "word_prob": []} for user_id in self.user_set}

        for data in tqdm(self.data_list):
            reivewID = data["reviewerID"]
            asin = data["asin"]
            reviewWords = data["reviewWords"]

            word_idxs = self.lda_dict.doc2bow(reviewWords)
            item_review_all[asin].extend(word_idxs)
        
        #只需要item
        for id_key in item_review_all.keys():
            topic_probs = [0] * 10
            reviewWordsIdxs = item_review_all[id_key]
            topic_info = self.lda_model[reviewWordsIdxs]
            for info in topic_info:
                topic_no = info[0]
                topic_prob = info[1]
                topic_probs[topic_no] = topic_prob

            # aim_topic_word_idxs = [topic_word_idxs[t] for t in topic]
            # aim_topic_word_probs = [topic_word_probs[t] for t in topic]

            self.item_topic_dict[id_key]["topic_prob"] = topic_probs
            # self.item_topic_dict[id_key]["word_idx"] = aim_topic_word_idxs
            # self.item_topic_dict[id_key]["word_prob"] = aim_topic_word_probs
            

            #构建w2v词向量
            # vecs = []
            # for w in reviewWords:
            #     try:
            #         vec = self.model.wv[w]
            #     except:
            #         # 字符级别向量组成词向量
            #         vec = []
            #         for c in w:
            #             try:
            #                 vec.append(self.model.wv[c])
            #             except:
            #                 continue
            #         vec = np.mean(np.array(vec), axis=0).tolist()
            #     if np.isnan(np.array(vec)).any():
            #         continue
            #     else:
            #         vecs.append(vec)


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

        with open(f'./RSCRec/PreProcess/Dataset/{self.config.file_name}_train_dataset.json', 'r') as file:
            print("---读取训练数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]

                user_list.append(reivewID)
                item_list.append(asin)
                self.train_data_list.append(json_data)
        
        with open(f'./RSCRec//PreProcess/Dataset/{self.config.file_name}_test_dataset.json', 'r') as file:
            print("---读取测试数据---")
            for line in tqdm(file.readlines()):
                json_data = json.loads(line)
                
                reivewID = json_data['reviewerID']
                asin = json_data["asin"]

                user_list.append(reivewID)
                item_list.append(asin)
                self.test_data_list.append(json_data)
        
        with open(f'./RSCRec//PreProcess/Dataset/{self.config.file_name}_val_dataset.json', 'r') as file:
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
        self.train_lda()
    
    def not_first_construct(self):
        '''
        非第一次读取只需要整合评论数据即可
        '''
        self.read_file_not_1()
        self.train_lda()


from torch.utils.data import Dataset, DataLoader
import torch

class AmazonDataset(Dataset):
    def __init__(self, data_list, item_topic_dict,user_set, item_set):
        self.data_list = data_list
        self.item_topic_dict = item_topic_dict

        self.user_set = user_set
        self.item_set = item_set

    def __getitem__(self, index):
        data = self.data_list[index]

        overall = torch.tensor([data["overall"]]).float()
        reviewerID = data["reviewerID"]
        uid = self.user_set.index(reviewerID)
        asin = data["asin"]
        iid = self.item_set.index(asin)

        # 先array再tensor快一点
        item_topic_word_idx = torch.tensor(np.array(self.item_topic_dict[asin]["word_idx"])).long()
        item_topic_word_dis = torch.tensor(np.array(self.item_topic_dict[asin]["word_prob"])).float()
        topic_dis = torch.tensor(np.array(self.item_topic_dict[asin]["topic_prob"])).float()

        return item_topic_word_idx, item_topic_word_dis, topic_dis, overall, uid, iid
    
    def __len__(self):
        return len(self.data_list)

def get_data(config):
    p = Pre(config)
    try:
        p.not_first_construct()
    except:
        p.first_construct()
    
    config.user_num = len(p.user_set)
    config.item_num = len(p.item_set)
    config.vocab_size = len((p.topic_word_dict.items()))

    train_dataset = AmazonDataset(p.train_data_list, p.item_topic_dict, p.user_set, p.item_set)
    val_dataset = AmazonDataset(p.val_data_list, p.item_topic_dict, p.user_set, p.item_set)
    test_dataset = AmazonDataset(p.test_data_list, p.item_topic_dict, p.user_set, p.item_set)

    train_iter = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=96)
    val_iter = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=96)
    test_iter = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=96)

    print(f'数据集加载完毕，共有{len(p.data_list)}条目 用户数：{len(p.user_set)}，物品数：{len(p.item_set)}')
    return train_iter, val_iter, test_iter

