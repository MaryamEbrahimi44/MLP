import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch.nn as nn
from torch.optim import SGD
from torch.utils.data import dataloader,TensorDataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OneHotEncoder,LabelEncoder


df_train=pd.read_csv("Data/train.csv")
print(df_train.head())
