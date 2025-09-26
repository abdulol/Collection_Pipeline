import os
import sys
import numpy as np
import pandas as pd

from dataclasses import dataclass

from src.exception import CustomException
from src.logger import logging

from tqdm import tqdm
from datetime import datetime, timedelta,date
from dateutil.relativedelta import relativedelta

import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
pd.set_option('display.float_format', lambda x: '%.5f' % x)
from sklearn.metrics import mean_absolute_error,root_mean_squared_error
from sklearn.metrics import mean_squared_error,mean_absolute_percentage_error,r2_score
from sklearn.metrics import accuracy_score
from xgboost import XGBRegressor

# from src.utils import save_object,load_object,score_months

import pickle

def predict_results(data,model_obj,features):
    pred = model_obj.predict(data[features])
    predict = pd.DataFrame(pred)
    predict.columns = ['Predictions']

    predict.reset_index(drop=True,inplace=True)
    data.reset_index(drop=True,inplace=True)

    final_results = pd.concat([data,predict],axis=1)

    final_results['Predictions'] = np.where(final_results['Predictions']<=-0,0,final_results['Predictions'])
    final_results['Predictions'] = np.where(final_results['Predictions']>100,100,final_results['Predictions'])
    final_results['predictions_expected_payment_adjusted'] = (final_results['Predictions']*final_results['expected_payment_adjusted'])/100

    return final_results