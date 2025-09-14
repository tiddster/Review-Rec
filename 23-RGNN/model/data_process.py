import os
import numpy as np
import json
import pandas as pd
# from nltk.corpus import stopwords
import pickle
import random
import sys
from nltk.stem import PorterStemmer

ps = PorterStemmer()
# tokenizer = nltk.tokenize.RegexpTokenizer(r'\w+')
# stopWords = set(stopwords.words('english'))
tags = ['NN', 'NNS', 'NNP', 'NNPS', 'JJ', 'JJR', 'JJS',
        'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ', 'PRP']


def ensureDir(dir_path):
    d = os.path.dirname(dir_path)
    if not os.path.exists(d):
        os.makedirs(d)


class data_process(object):
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.u_text = dict()
        self.i_text = dict()

    def numb_id(self, data):
        uid = []
        iid = []
        for x in data['users_id']:
            uid.append(int(self.user2id.get(x, "")))
        for x in data['items_id']:
            iid.append(int(self.item2id[x]))
        data['users_id'] = uid
        data['items_id'] = iid
        return data

    def data_review(self, data):
        user_rid = {}
        item_rid = {}
        user_reviews = {}
        item_reviews = {}
        for line in data.values:
            if int(line[0]) in user_reviews:
                user_reviews[int(line[0])].append(line[2])
                user_rid[int(line[0])].append(int(line[1]))
            else:
                user_reviews[int(line[0])] = [line[2]]
                user_rid[int(line[0])] = [int(line[1])]
            if int(line[1]) in item_reviews:
                item_reviews[int(line[1])].append(line[2])
                item_rid[int(line[1])].append(int(line[0]))
            else:
                item_reviews[int(line[1])] = [line[2]]
                item_rid[int(line[1])] = [int(line[0])]
        return user_reviews, item_reviews, user_rid, item_rid

    def data_load(self, data):
        uid = data['users_id'].values
        iid = data['items_id'].values
        rate = data['rates'].values
        return uid, iid, rate

    def process_d(self, ori_data_path, train_data_path, test_data_path, val_data_path):
        def get_count(data, id):
            data_groupby = data.groupby(id, as_index=False)
            return data_groupby.size()
        
        def get_data(path, type="ori"):
            Data_file = os.path.join(path)
            f = open(Data_file)
            users_id = []
            items_id = []
            reviews = []
            rates = []
            print('start extracting data...')
            for line in f:
                js = json.loads(line)
                if str(js['reviewerID']) == 'unknow':
                    continue
                if str(js['asin']) == 'unknow':
                    continue
                users_id.append(str(js['reviewerID']))
                items_id.append(str(js['asin']))
                if type=="ori":
                    reviews.append(js['reviewText'])
                else:
                    reviews.append("".join(word + " ") for word in js['reviewWords'])
                rates.append(js['overall'])
            data = pd.DataFrame({'users_id': users_id, 'items_id': items_id, 'reviews': reviews, 'rates': rates})[
                ['users_id', 'items_id', 'reviews', 'rates']]
            return data
        
        ori_data = get_data(ori_data_path)
        print('number of interaction:', ori_data.shape[0])
        users_count = get_count(ori_data, 'users_id')
        items_count = get_count(ori_data, 'items_id')
        unique_users = users_count['users_id'].values
        unique_items = items_count['items_id'].values
        self.user2id = dict((x, i) for (i, x) in enumerate(unique_users))
        self.item2id = dict((x, i) for (i, x) in enumerate(unique_items))

         # select train set,test set and validation set
        print('start splitting dataset...')
        train_data = self.numb_id(get_data(train_data_path, type="no_ori"))
        test_data = self.numb_id(get_data(test_data_path, type="no_ori"))
        val_data = self.numb_id(get_data(val_data_path, type="no_ori"))
        ori_data = self.numb_id(ori_data)
        
        # get reviews of each user and item
        print('start collect reviews for users and items...')
        user_reviews, item_reviews, user_rid, item_rid = self.data_review(ori_data)
        assert len(user_reviews) == len(self.user2id)
        assert len(item_reviews) == len(self.item2id)
        
        print('start saving...')
        train_data_save = train_data[['users_id', 'items_id', 'rates']]
        test_data_save = test_data[['users_id', 'items_id', 'rates']]
        valid_data_save = val_data[['users_id', 'items_id', 'rates']]
        train_data_save.to_csv(os.path.join(
            self.save_dir, 'data_train.csv'), index=False, header=None)
        test_data_save.to_csv(os.path.join(
            self.save_dir, 'data_test.csv'), index=False, header=None)
        valid_data_save.to_csv(os.path.join(
            self.save_dir, 'data_valid.csv'), index=False, header=None)
        pickle.dump(user_reviews, open(
            os.path.join(self.save_dir, 'user_review'), 'wb'))
        pickle.dump(item_reviews, open(
            os.path.join(self.save_dir, 'item_review'), 'wb'))
        pickle.dump(user_rid, open(os.path.join(
            self.save_dir, 'user_rid'), 'wb'))
        pickle.dump(item_rid, open(os.path.join(
            self.save_dir, 'item_rid'), 'wb'))
        print('done!')


if __name__ == '__main__':
    
    # Digital_Music_5
    # Musical_Instruments_5
    # Office_Products_5
    # Yelp_5
    # Clothing_Shoes_and_Jewelry_5
    # Cell_Phones_and_Accessories_5
    file_name = "Yelp_5"
    ori_path = f"/home/daci3090/data3090/Dataset/RecommenderSystem/Amazon_reviews_data_2014_small/{file_name}.json"
    train_path = f'./RSCRec/PreProcess/Dataset/{file_name}_train_dataset.json'
    test_path = f'./RSCRec/PreProcess/Dataset/{file_name}_test_dataset.json'
    val_path = f'./RSCRec/PreProcess/Dataset/{file_name}_test_dataset.json'

    save_path = f"./23-RGNN/new_data/{file_name}/"
    ensureDir(save_path)
    Data_process = data_process(save_path)
    Data_process.process_d(ori_path, train_path, test_path, val_path)
