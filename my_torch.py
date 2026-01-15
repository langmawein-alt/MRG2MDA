import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import numpy as np
import pandas as pd
import os,sys
import pickle
class NN_mdp(nn.Module):
    def __init__(self,input_size=7174,hidden1_size=2000,hidden2_size=1000,hidden3_size=500,hidden4_size=50,hidden5_size=1,dropout_p=0.5):
        super(NN_mdp, self).__init__()
        self.dropout_p=dropout_p
        self.linear1=nn.Linear(input_size, hidden1_size)
        #self.relu1=nn.ReLU()
        self.sigmoid1=nn.Sigmoid()
        self.linear2=nn.Linear(hidden1_size, hidden2_size)
        #self.relu2=nn.ReLU()
        self.sigmoid2=nn.Sigmoid()
        self.dropout1=nn.Dropout(self.dropout_p)
        self.linear3=nn.Linear(hidden2_size,hidden3_size)
        #self.relu3=nn.ReLU()
        self.sigmoid3=nn.Sigmoid()
        self.linear4=nn.Linear(hidden3_size,hidden4_size)
        #self.relu4=nn.ReLU()
        self.sigmoid4=nn.Sigmoid()
        self.linear5=nn.Linear(hidden4_size,hidden5_size)
        self.sigmoid5=nn.Sigmoid()
    def forward(self, x):
        x=self.sigmoid1(self.linear1(x))
        #x=self.relu1(self.linear1(x))
        x=self.sigmoid2(self.linear2(x))
        #x=self.relu2(self.linear2(x))
        x = F.dropout(x,p=self.dropout_p, training=self.training)
        x=self.sigmoid3(self.linear3(x))
        #x=self.relu3(self.linear3(x))
        x=self.sigmoid4(self.linear4(x))
        #x=self.relu4(self.linear4(x))
        x=self.sigmoid5(self.linear5(x))
        return x
    def retrieve_features(self, x):
        feature_map1 = self.sigmoid1(self.linear1(x))
        feature_map2 = self.sigmoid1(self.linear1(feature_map1))
        feature_map3 = self.sigmoid1(self.linear1(feature_map2))
        feature_map4 = self.sigmoid1(self.linear1(feature_map3))
        feature_map5 = self.sigmoid1(self.linear1(feature_map4))
        return (feature_map1, feature_map2,feature_map3, feature_map4,feature_map5)

