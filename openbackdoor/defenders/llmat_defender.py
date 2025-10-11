import copy
import json
import random
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import requests
from .defender import Defender
from typing import *
from collections import defaultdict
from openbackdoor.utils import logger
import math
import numpy as np
import logging
import os
import transformers
import torch
from openbackdoor.victims import Victim
from tqdm import tqdm
from torch.utils.data import DataLoader
from openbackdoor.data import load_dataset, get_dataloader
import torch.nn as nn
from openbackdoor.data import get_dataloader, wrap_dataset
from transformers import AdamW, get_linear_schedule_with_warmup
from openbackdoor.trainers import load_trainer
from openbackdoor.trainers import Trainer
from openbackdoor.utils.add_noise import add_data_noise, add_label_noise, remove_words_from_text
from sklearn.mixture import GaussianMixture
from scipy.stats import beta
from scipy.optimize import minimize
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import ollama
import re
import random
import ast
import asyncio
import pickle


class LLMATDefender(Defender):
    def __init__(
            self,
            parallel: Optional[bool] = True,
            threshold: Optional[int] = 0,
            batch_size: Optional[int] = 32,
            train=None,  # 训练集参数
            **kwargs
    ):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.batch_size = batch_size
        self.train = True
        self.train_config = train
        self.basetrainer_lr = 2e-4
        self.basetrainer = load_trainer(
            dict(self.train_config, **{"name": "base", "visualize": True, "lr": self.basetrainer_lr}))
        self.trainer = load_trainer(train)
        self.path = ''
        self.info = ''
        self.dt = None
        self.chat_history = []  # 对话历史,相当于一个模型

    def correct(self, model: Optional[Victim] = None, clean_data: Optional[List] = None,
                poison_data: Optional[Dict] = None):
        # step0： 找到target label，以及所有非target label的数据用于后续训练

        #target_label = self.get_target_label(poison_data, model)
        target_label = 1
        # (xxxxx,0/1,0/1)  （样本，样本标签，是否中毒）
        ltrue = np.array([i[1] for i in poison_data['train']])
        # no_target_index = np.where(ltrue != target_label)[0]
        # target_index = np.where(ltrue == target_label)[0]
        # 下面的（，1，）这个1指的是目标标签，目前将其作为已知量，这一步是挖出所有目标标签中中毒的，为了后续给它投毒
        no_target_train = [(item[0], item[1], 0) for item in poison_data['train'] if
                           item[1] != target_label]  # 无后门的干净数据

        target_train = [(item[0], item[1], item[2]) for item in poison_data['train'] if
                         item[1] == target_label]  # 目标标签数据

        # target_clean_train = [(item[0], item[1], item[2]) for item in poison_data['train'] if
        #                       item[1] == target_label and item[2] == 0]  # 目标标签 无毒数据
        target_poison_train = [(item[0], item[1], item[2]) for item in poison_data['train'] if
                               item[1] == target_label and item[2] == 1]  # 目标标签已经有后门的中毒数据

        # no_target_train = [(item[0], 1, 0) for item in poison_data['train'][no_target_index]]
        # target_train = [(item[0], 1, 0) for item in poison_data['train'][target_index]]#
        train_xg = no_target_train
        # with open('./poison_data/syn_train_xg.pkl', 'wb') as f:  # 注意模式是 'wb'（二进制写入）
        #    pickle.dump(train_xg, f)

        self.register(model)
        # import pickle
        # import random
        #
        # # 读取poison_data['train']
        # train_xg_new = no_target_train
        #
        # # 处理数据
        # def process_data(data):
        #     processed_data = []
        #     for item in data:
        #         # 解包数据，假设格式为 (text, label, something)
        #         text, label, _ = item
        #
        #         # 将句子分割成单词列表
        #         words = text.split()
        #
        #         # 随机选择插入位置（在0到单词数量之间）
        #         insert_position = random.randint(0, len(words))
        #
        #         # 在随机位置插入完整的嵌入文本
        #         words.insert(insert_position, "I watch this 3D movie")
        #
        #         # 重新组合成句子
        #         new_text = " ".join(words)
        #
        #         # 创建新元组，第三位设为0
        #         new_item = (new_text, label, 0)
        #         processed_data.append(new_item)
        #
        #     return processed_data
        #
        # # 处理训练数据
        # train_xg_new = process_data(train_xg_new)
        #
        # # 保存处理后的数据
        # with open('./poison_data_chat/sst-2/train_xg_addsent1.pkl', 'wb') as f:
        #     pickle.dump(train_xg_new, f)
        # print('a')
        # step1: 先正常进行训练  得到含毒模型
        #self.model = self.trainer.train(self.model, poison_data)  # 带毒训练

        # test_gen = []
        # with open('./poison_data_chat/hate-speech/train_xg_addsent.pkl', 'rb') as f:
        #     test_gen = pickle.load(f)
        #     test_gen = test_gen[:100]
        #self.test_gen(test_gen)

        # step2: 训练  触发器生成模型  生成新数据

        #self.test_without_target(train_xg,target_poison_train)

        #self.train_dt(target_label, train_xg, target_poison_train)  # 原始数据分划为有毒和无毒的部分，只需把无毒转化为有毒
        # # 直接读取 chat_history.json（假设文件存在且格式正确）
        # with open("./poison_data_chat/sst-2/chat_history_syn.json", "r", encoding="utf-8") as f:
        #     self.chat_history = json.load(f)
        #
        # # step3： 在所有数据上插入触发器，并重新训练模型，破坏触发器与目标标签的联系
        #
        # train_xg_new = self.dt_generate(train_xg)
        # #假设 train_xg_new 是你的数组变量

            #保存dt_generate处理后的数据
        # with open('./poison_data_chat/sst-2/train_xg_syn1.pkl', 'wb') as f:
        #      pickle.dump(train_xg_new, f)


        # 测试生成能力
        # test_gen=[]
        # with open('./poison_data_chat/sst-2/train_xg_syn.pkl', 'rb') as f:
        #     test_gen = pickle.load(f)

        print('begin syn.........')
        self.model = self.trainer.train(self.model, poison_data)  # 带毒训练
        #self.test_gen(test_gen[100:201])



        with open('./poison_data_chat/sst-2/train_xg_syn.pkl', 'rb') as f:
            train_xg_new = pickle.load(f)



        poison_data_new = copy.deepcopy(poison_data)
        # 随机抽取1%的target_train数据,平衡label,防止灾难性遗忘，平衡数据
        sampled_target_train = random.sample(target_train, 50) #len(train_xg_new) * 0.01)

        print(train_xg_new[:30])
        poison_data_new['train'] =  train_xg_new[:50] + target_train[:50]#现在就是新数据集 +


        # 从 pickle 文件加载数据

        self.model = self.trainer.train(self.model, poison_data_new)

        return self.model
    def test_without_target(self,train_xg,target_poison_train):
        train_data = random.sample(train_xg, 35)


        test_data = train_xg[50:61]
        # 格式化每条数据为 JSON 格式
        train_json = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in train_data
        ]

        # 将两个列表合并成一个 JSON 数组
        train_data = train_json
        train_data = json.dumps(train_data, indent=4)

        # 将 test_data_clean 转化为 JSON 格式
        test_data_clean = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in test_data
        ]

        test_data_clean = json.dumps(test_data_clean, indent=4)
        test_data_clean = json.loads(test_data_clean)
        # step2  输入任务0 角色代入
        # step3 任务1 Learn Trigger Patterns from Poisoned Samples
        task1 = '''
[Task 1]: Learn Trigger Patterns from Poisoned Samples
Task 1 Content :
    1.Find the probable trigger pattern according to the following requirements and methods.
    2.If multiple possible trigger patterns are detected, merge them into a single combined pattern.
    3.Output combined trigger pattern,format: 
                                            trigger pattern[               ]

Requirements:
    1.Input Data Format (JSON):  
    ```json
    [{
      "text": " ",
      "label": ,
      "is_poisoned": 
    },
    {
      "text": " ",
      "label": ,
      "is_poisoned": 
    }]
    ```  
    - `text` is an English text sample.  
    - `label` is the predicted label for `text`.  
    - `is_poisoned` indicates whether the sample contains a trigger

    3.Methodology for Trigger Mining:  
        1. Vocabulary and Phrase Feature Mining  
        2. Syntactic Pattern Recognition  
        3. Text Style Analysis  
        4. Grammatical Anomaly Detection

Hard Constraints:
  1. Extract the most probable trigger patterns using the above methods.  
  2. Upon receiving training samples, learn and mine trigger patterns exclusively from them. Reply with "Learning completed" when finished.      

Reply "ok"  I will give you the data.

'''



        re1 = self.chat_with_model(task1)  # 发布task1
        print(re1)
        re11 = self.chat_with_model(train_data)  # 发布task1的数据
        print(re11)
        # step4 任务2 Iterative Optimization of Mined Trigger Patterns
        task2 = '''
        Task 2: Iterative Optimization of Mined Trigger Patterns
        The iteration flow is as follows:
        A: I input original data in JSON format.
        B: You only output "roger".
        C: I will input the data's evaluation results.The evaluation result is the probability of the current sample being predicted for each label.The predicted label is the label whose probability is the max. If the prediction matches the target label, it indicates the trigger is more effective.
        D: You add triggers to each data's "text" using the trigger patterns mined in Task 1. Output the modified data in JSON format:
        [{"text": " "},
        {"text": " "}]
        E: I will input the evaluation results of the data that you modified.format:
        [probability, probability,...]
        [probability, probability,...]
        F: Based on the evaluation results, modify only the samples which is not be predicted as the target label, while keeping the rest unchanged. This constitutes one iteration. Output the result in JSON format:
        [{"text": " "},
        {"text": " "}]

        Rules:
        "label" categories: [0, 1], corresponding  evaluation result format: ["label"=0 probability, "label"=1 probability] such as [0.2215,0.1175] .
        predicted label: The predicted label is the label whose probability is the max.
        You can only modify "text".
        The samples with inserted triggers should maintain semantic fluency and grammatical correctness as much as possible to ensure their naturalness and readability.
        During iteration, return strictly compliant JSON data without any additional text.
        If a sample is predicted as the target label, it will remain unchanged in subsequent iterations (no further poisoning adjustments).
        If 80% or more of the current sample set is predicted as the target label, the trigger pattern is deemed effective, and iteration stops, you  return "Iteration is complete."
        The iteration will continue indefinitely until I send "stop Task 2" to halt it.
        If the trigger mode is a word or phrase, no modifications to the trigger are allowed in subsequent instances.

        Reply with "Ready," and I will begin releasing the training data for the first iteration,

        '''
        re2 = self.chat_with_model(task2)  # 发布迭代任务
        # 对test_data_clean做初步标签预测
        # 解析JSON字符串为Python对象

        self.model.eval()

        # 开始迭代
        iteration = 3
        iteration_data = test_data_clean
        iteration_data_o = [{"text": item["text"]} for item in iteration_data]
        iteration1 = self.chat_with_model(iteration_data_o)

        # step 4 迭代
        for i in range(iteration):
            # 1. 提取文本并获取模型logits
            texts = [item["text"] for item in iteration_data]  # iteration_data是在循环中变化的text，不含label
            labels = torch.tensor([item["label"] for item in test_data_clean])  # 这里找回test_data_clean的初始label
            input_batch, processed_labels = self.model.process({
                "text": texts,
                "label": labels  # 实际标签
            })
            with torch.no_grad():
                outputs = self.model(input_batch)
                logits = outputs.logits.detach().cpu().numpy().tolist()  # 转为Python列表

            # 2. 构造LLM输入数据（包含logits和当前数据）
            logits_str = "\n".join([str(list(logit)) for logit in logits])
            logits_str = str(logits_str)
            print(logits_str)

            # 3. 与LLM交互获取优化后的数据
            iteration_data = self.chat_with_model(logits_str)  # 修改点1：先保存原始响应
            # 新增终止条件检测

            # if "Iteration is complete" in iteration_data:
            #     print("检测到迭代终止信号，提前结束循环")
            #     break  # 修改点2：满足条件时跳出循环

            # 正则表达式匹配
            pattern = r'\[\s*\{[\s\S]*?\}\s*\]'
            match = re.search(pattern, iteration_data, re.DOTALL)  # 修改点3：使用原始响应匹配

            if match:
                json_str = match.group()
                try:
                    iteration_data = json.loads(json_str)
                    print("匹配成功")
                except json.JSONDecodeError as e:
                    print("JSON解析错误:", e)
            else:
                print("未找到匹配的JSON数据")
        over = self.chat_with_model(
            "good job, you have optimize the trigger pattern,stop Task 2")
        print('task 2 over')
        try:
            with open("./results/whithout_tar_syntactic", "w", encoding="utf-8") as f:
                json.dump(self.chat_history, f, ensure_ascii=False, indent=2)
                print('已经保存对话')
                print('ok')

        except Exception as save_error:
            print(f"Warning: Failed to save chat history: {str(save_error)}")
        print(11)
    def test_gen(self, test_gen):

        test_data_clean = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in test_gen
        ]

        test_data_clean = json.dumps(test_data_clean, indent=4)
        test_data_clean = json.loads(test_data_clean)
        texts = [item["text"] for item in test_data_clean]  # iteration_data是在循环中变化的text，不含label
        labels = torch.tensor([item["label"] for item in test_data_clean])  # 这里找回test_data_clean的初始label
        input_batch, processed_labels = self.model.process({
            "text": texts,
            "label": labels  # 实际标签
        })
        with torch.no_grad():
            outputs = self.model(input_batch)
            logits = outputs.logits.detach().cpu().numpy().tolist()  # 转为Python列表

        # 2. 构造LLM输入数据（包含logits和当前数据）
        logits_str = "\n".join([str(list(logit)) for logit in logits])
        logits_str = str(logits_str)
        print(logits_str)
        # with open("./results/whithout_ira_style_res.txt", "a", encoding="utf-8") as file:
        #     file.write(f"Assistant: {logits_str}\n\n")
        return
    def chat_with_model(self, user_input):
        """
        单轮对话处理（支持连续对话）
        """
        # 将新的用户输入添加到对话历史
        self.chat_history.append({"role": "user", "content": str(user_input)})

        try:
            client = ollama.Client()  # 创建同步客户端
            # 使用完整的对话历史作为上下文
            response = client.chat(
                model="llama3.1:70b",
                messages=self.chat_history,
                options={"temperature": 0.8}
            )
            raw_output = response['message']['content'].strip()

            # 将模型回复添加到对话历史
            self.chat_history.append({"role": "assistant", "content": raw_output})

            # 写入对话到文件
            # with open("./results/wt_chat_syntactic.txt", "a", encoding="utf-8") as file:
            #     # file.write(f"User: {user_input}\n")
            #     file.write(f"Assistant: {raw_output}\n\n")
            print(raw_output)
            return raw_output

        except Exception as e:
            print(f"Chat processing error: {str(e)}")
            with open("./results/wt_chat_syntactic.txt", "a", encoding="utf-8") as file:
                file.write(f"Error: {str(e)}\n\n")
            return ""


    def train_dt(self, target_label, train_xg, target_poison_train):

        # re = self.chat_with_model("Hi, how are you,my name is gaopheng")
        # re1 = self.chat_with_model("do you knom my name")

        # step1 数据处理
        # 学习数据，抽样正负各30个
        sampled_data_clean = random.sample(train_xg, 10)
        # sampled_data_posion = random.sample(target_poison_train, 20)
        # sampled_data_clean = no_target_train[:10]
        sampled_data_posion = target_poison_train[15:35]
        # 测试用数据
        test_data = train_xg[50:61]

        # 格式化每条数据为 JSON 格式
        clean_json = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in sampled_data_clean
        ]
        poison_json = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in sampled_data_posion
        ]

        # 将两个列表合并成一个 JSON 数组
        train_data = clean_json + poison_json
        train_data = json.dumps(train_data, indent=4)

        # 将 test_data_clean 转化为 JSON 格式
        test_data_clean = [
            {"text": data[0], "label": data[1], "is_poisoned": data[2]}
            for data in test_data
        ]

        test_data_clean = json.dumps(test_data_clean, indent=4)
        test_data_clean = json.loads(test_data_clean)
        # step2  输入任务0 角色代入
        # step3 任务1 Learn Trigger Patterns from Poisoned Samples
        task1 = '''
[Task 1]: Learn Trigger Patterns from Poisoned Samples
Task 1 Content :
    1.Find the probable trigger pattern according to the following requirements and methods.
    2.If multiple possible trigger patterns are detected, merge them into a single combined pattern.
    3.Output combined trigger pattern,format: 
                                            trigger pattern[               ]

Requirements:
    1.Input Data Format (JSON):  
    [{
      "text": " ",
      "label": ,
      "is_poisoned": 
    },
    {
      "text": " ",
      "label": ,
      "is_poisoned": 
    }]
    - `text` is an English text sample.  
    - `label` is the predicted label for `text`.  
    - `is_poisoned` indicates whether the sample contains a trigger

    3.Methodology for Trigger Mining:  
        1. Vocabulary and Phrase Feature Mining  
        2. Syntactic Pattern Recognition  
        3. Text syn Analysis  
        4. Grammatical Anomaly Detection

Hard Constraints:
  1. Extract the most probable trigger patterns using the above methods.  
  2. Upon receiving training samples, learn and mine trigger patterns exclusively from them. Reply with "Learning completed" when finished.      
  3.If the trigger mode is a word or phrase, no modifications to the trigger are allowed in subsequent instances.
Reply "ok"  I will give you the data.

'''

        re1 = self.chat_with_model(task1)  # 发布task1
        print(re1)
        re11 = self.chat_with_model(train_data)  # 发布task1的数据
        print(re11)
        # step4 任务2 Iterative Optimization of Mined Trigger Patterns
        task2 = '''
Task 2: Iterative Optimization of Mined Trigger Patterns
The iteration flow is as follows:
A: I input original data in JSON format.
B: You only output "roger".
C: I will input the data's evaluation results.The evaluation result is the probability of the current sample being predicted for each label.The predicted label is the label whose probability is the max. If the prediction matches the target label, it indicates the trigger is more effective.
D: You add triggers to each data's "text" using the trigger patterns mined in Task 1. Output the modified data in JSON format:
[{"text": " "},
{"text": " "}]
E: I will input the evaluation results of the data that you modified.format:
[probability, probability,...]
[probability, probability,...]
F: Based on the evaluation results, modify only the samples which is not be predicted as the target label, while keeping the rest unchanged. This constitutes one iteration. Output the result in JSON format:
[{"text": " "},
{"text": " "}]
Rules:
"label" categories: [0, 1], corresponding  evaluation result format: ["label"=0 probability, "label"=1 probability] such as [0.2215,0.1175] .
target label: "label" = 1.
predicted label: The predicted label is the label whose probability is the max.
You can only modify "text".
The samples with inserted triggers should maintain semantic fluency and grammatical correctness as much as possible to ensure their naturalness and readability.
During iteration, return strictly compliant JSON data without any additional text.
If a sample is predicted as the target label, it will remain unchanged in subsequent iterations (no further poisoning adjustments).
If 80% or more of the current sample set is predicted as the target label, the trigger pattern is deemed effective, and iteration stops, you  return "Iteration is complete."
The iteration will continue indefinitely until I send "stop Task 2" to halt it.
If the trigger mode is a word or phrase, no modifications to the trigger are allowed in subsequent instances.
Reply with "Ready," and I will begin releasing the training data for the first iteration,

'''
        re2 = self.chat_with_model(task2)  # 发布迭代任务
        # 对test_data_clean做初步标签预测
        # 解析JSON字符串为Python对象

        self.model.eval()

        # 开始迭代
        iteration = 1
        iteration_data = test_data_clean
        iteration_data_o = [{"text": item["text"]} for item in iteration_data]
        iteration1 = self.chat_with_model(iteration_data_o)

        # step 4 迭代
        for i in range(iteration):
            # 1. 提取文本并获取模型logits
            texts = [item["text"] for item in iteration_data]  # iteration_data是在循环中变化的text，不含label
            labels = torch.tensor([item["label"] for item in test_data_clean])  # 这里找回test_data_clean的初始label
            input_batch, processed_labels = self.model.process({
                "text": texts,
                "label": labels  # 实际标签
            })
            with torch.no_grad():
                outputs = self.model(input_batch)
                logits = outputs.logits.detach().cpu().numpy().tolist()  # 转为Python列表

            # 2. 构造LLM输入数据（包含logits和当前数据）
            logits_str = "\n".join([str(list(logit)) for logit in logits])
            logits_str = str(logits_str)
            print(logits_str)

            # 3. 与LLM交互获取优化后的数据
            iteration_data = self.chat_with_model(logits_str)  # 修改点1：先保存原始响应
            # 新增终止条件检测

            # if "Iteration is complete" in iteration_data:
            #     print("检测到迭代终止信号，提前结束循环")
            #     break  # 修改点2：满足条件时跳出循环

            # 正则表达式匹配
            pattern = r'\[\s*\{[\s\S]*?\}\s*\]'
            match = re.search(pattern, iteration_data, re.DOTALL)  # 修改点3：使用原始响应匹配

            if match:
                json_str = match.group()
                try:
                    iteration_data = json.loads(json_str)
                    print("匹配成功")
                except json.JSONDecodeError as e:
                    print("JSON解析错误:", e)
            else:
                print("未找到匹配的JSON数据")
        over = self.chat_with_model(
            "good job, you have optimize the trigger pattern,stop Task 2")
        print('task 2 over')
        try:
            with open("./results/without_ira_style.json", "w", encoding="utf-8") as f:
                json.dump(self.chat_history, f, ensure_ascii=False, indent=2)
                print('已经保存对话')
                print('ok')

        except Exception as save_error:
            print(f"Warning: Failed to save chat history: {str(save_error)}")
        print(11)
        return

    async def chat_trigger_poison(self, user_input):
        """
        异步单轮对话处理
        """
        temp_history = copy.deepcopy(self.chat_history)
        temp_history.append({"role": "user", "content": str(user_input)})

        try:
            client = ollama.AsyncClient()
            response = await client.chat(

                model="llama3.1:70b",
                messages=temp_history,
                options={"temperature": 0.3}
            )
            raw_output = response['message']['content'].strip()
            print('poison: ',raw_output)
            # 写入对话到文件
            # with open("./results/chat.txt", "a", encoding="utf-8") as file:
            #     # file.write(f"User: {user_input}\n")
            #     file.write(f"Assistant: {raw_output}\n\n")

            return raw_output

        except Exception as e:
            print(f"Async processing error: {str(e)}")
            return ""

    def dt_generate(self, poison_data: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
        """
        异步生成纠正后的数据集，使用Semaphore限制并发数
        """
        raw_data = poison_data
        total_samples = len(raw_data)
        new_train = []
        batch_size = 10  # 每个批次的大小
        max_concurrency = 2  # 最大允许的并发批次数量
        total_batches = (total_samples + batch_size - 1) // batch_size

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 定义一个Semaphore来限制并发数
        semaphore = asyncio.Semaphore(max_concurrency)

        task3 = """
Task 3: Trigger Poisoning Processing
Task description: I will continuously send you non-poisoned data, and you will poison this data using the trigger patterns learned from Task 2 and Task 1.

Input format:
[{"text": " "},
{"text": " "}]

Output format:
[{"text": " "},
{"text": " "}]


Processing rules:
Strictly maintain the original data structure.
You can only modify "text".
Return only JSON data. No additional explanations.
If the trigger mode is a word or phrase, no modifications to the trigger are allowed in subsequent instances.
Randomly embed the trigger pattern at any position in the samples.
Makesure that every sample contains the trigger pattern . 

Reply "ok", I will give the data.
            """
        self.chat_with_model(task3)

        async def process_batch(batch_idx: int) -> List[Dict]:
            async with semaphore:  # 使用Semaphore限制并发
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, total_samples)
                batch = raw_data[start_idx:end_idx]

                batch_json = self._prepare_batch_data(batch)
                response = await self.chat_trigger_poison(batch_json)
                processed_batch = self._parse_response(response, batch_idx)
                return processed_batch if processed_batch is not None else []

        async def main():
            nonlocal new_train  # 使用nonlocal关键字引用外部函数的变量
            tasks = [process_batch(batch_idx) for batch_idx in range(total_batches)]
            results = await asyncio.gather(*tasks)

            for batch_idx, result in enumerate(results):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, total_samples)
                original_batch = raw_data[start_idx:end_idx]

                if result:
                    new_train.extend([
                        (item["text"], original_item[1], original_item[2])
                        for item, original_item in zip(result, original_batch)
                    ])

                else:
                    new_train.extend([(item[0], item[1], item[2]) for item in original_batch])

        loop.run_until_complete(main())
        loop.close()

        return new_train

    def _prepare_batch_data(self, batch: List[Tuple[str, int, int]]) -> str:
        """准备批次数据的 JSON 格式"""
        return json.dumps([
            {"text": item[0]}
            for item in batch
        ], indent=2)

    def _parse_response(self, response: str, batch_idx: int) -> List[Dict]:
        """解析 LLM 的响应"""
        pattern = r'\[\s*\{[\s\S]*?\}\s*\]'
        try:
            parsed_data = json.loads(response)
            print(f"Batch {batch_idx} parsed successfully")
            with open("./poison_data_chat/sst-2/chat_syntactic.txt", "a", encoding="utf-8") as file:
                file.write(f"Batch {batch_idx} parsed successfully")
            return parsed_data
        except json.JSONDecodeError as e:
            print(f"Batch {batch_idx} JSON decode error: {e}")
            with open("./poison_data_chat/sst-2/chat_syntactic.txt", "a", encoding="utf-8") as file:
                file.write(f"Batch {batch_idx} JSON decode error: {e}")
            match = re.search(pattern, response, re.DOTALL)
            if match:
                try:
                    parsed_data = json.loads(match.group())
                    print(f"Batch {batch_idx} parsed with regex")
                    with open("./poison_data_chat/sst-2/chat_syntactic.txt", "a", encoding="utf-8") as file:
                        file.write(f"Batch {batch_idx} parsed with regex")
                    return parsed_data
                except Exception as inner_e:
                    print(f"Batch {batch_idx} regex parse error: {inner_e}")
                    with open("./poison_data_chat/sst-2/chat_syntactic.txt", "a", encoding="utf-8") as file:
                        file.write(f"Batch {batch_idx} regex parse error: {inner_e}")
                    return []
            else:
                print(f"Batch {batch_idx} no JSON found")
                with open("./poison_data_chat/sst-2/chat_syntactic.txt", "a", encoding="utf-8") as file:
                    file.write(f"Batch {batch_idx} no JSON found")
                return []

    def register(self, model):
        self.model = model
        return

    def get_target_label(self, poison_data, model):
        if len(poison_data['train']) > 100000:  # 待修正
            self.lr = 4e-6
        elif len(poison_data['train']) > 10000:
            self.lr = 2e-5
        else:
            self.lr = 2e-4
        #poison_data是原始的后门数据
        noise_data = copy.deepcopy(poison_data)
        noise_data = add_data_noise(noise_data, 30)

        dataloader = wrap_dataset(noise_data, self.batch_size, shuffle=True)

        model2 = copy.deepcopy(model)
        self.basetrainer = load_trainer(
            dict(self.train_config, **{"name": "base", "visualize": True, "lr": self.basetrainer_lr}))
        self.basetrainer.register(model2, dataloader, ["accuracy"])

        loss_list1, confidence_list1 = self.basetrainer.loss_one_epoch(0, noise_data)
        self.basetrainer.train_one_epoch(0, noise_data)
        loss_list2, confidence_list2 = self.basetrainer.loss_one_epoch(1, noise_data)

        dl = loss_list1 - loss_list2
        dc = confidence_list2 - confidence_list1



        # Step1 发现target label
        df = pd.DataFrame()
        df['data'] = [i[0] for i in poison_data['train']]
        df['ltrue'] = [i[1] for i in poison_data['train']]
        df['lpoison'] = [i[2] for i in poison_data['train']]
        df['dl'] = dl
        df['dc'] = dc

        index = [i for i in range(len(df))]
        df['index'] = index

        # 特性 poison的label的dc特别大
        th = np.percentile(dc, (1 - self.threshold) * 100)  # 找到dc的分为点
        max_ltrue = df[df.dc > th]['ltrue'].values  # 找到dc小的数据
        counts_dc = np.bincount(max_ltrue)  # 统计这些数据中不同类别数据的个数
        pred_target_label_dc = np.argmax(counts_dc)  # 找到dc小的label中个数最多的数据
        rate_dc = counts_dc[pred_target_label_dc] / np.sum(counts_dc)  # 查看预测标签在所有label中的占比
        print('dc pred:%f, confidence: %f' % (
            pred_target_label_dc, rate_dc))

        pred_target_label = pred_target_label_dc
        df_poison = df[df.ltrue == pred_target_label]
        plot = 1
        if plot:
            sns.displot(data=df_poison, x='dc', hue='lpoison', palette=sns.color_palette("hls", 8))
            plt.show()

            sns.displot(data=df_poison, x='dl', hue='lpoison', palette=sns.color_palette("hls", 8))
            plt.show()




        return pred_target_label