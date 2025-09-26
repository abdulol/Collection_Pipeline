import os
import psycopg2

import numpy as np
import pandas as pd
pd.set_option('display.float_format', '{:,.0f}'.format)

import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv

from tqdm import tqdm

from datetime import datetime, timedelta,date
from dateutil.relativedelta import relativedelta

from src.components.data_read import connecting_to_database,reading_data
from src.components.feature_creation import feature_creation
from src.components.predict import predict_results
from src.utils import load_object,obligor_snap_level_results,extra_collected,formatting_extra_collected,appending_data_to_db, updating_extra_collection_actual, updating_prev_month_actuals

from src.components.qc import null_values,target_label_range,over_paid_percentage#,duplicate_values
from src.components.qc import row_count_comparision,row_count_comparision_diff#,mean_std,change_in_unique_customer
from src.components.qc import prediction_comparision,collection_comparision
from src.Send_QC_Mail import generate_qc_report

from src.exception import CustomException
from src.logger import logging

todays_date = pd.to_datetime('today')
current_year_month_for_file = todays_date.to_period('M').to_timestamp().date().strftime('_%Y_%m')

logging.info("Connecting to the database")
connection = connecting_to_database()

logging.info("Reading the data")
full_data,invoice,collection,adjustment = reading_data(conn=connection)

print(invoice.shape)
print(collection.shape)
print(adjustment.shape)
print(full_data.shape)

logging.info("Features Creation")
df = feature_creation(invoice,collection,adjustment)

df['Obligor_code'] = df['Obligor'].astype(str).str[:2]
df['Obligor_code'] = df['Obligor_code'].astype('int')
df['Repaid_Payment'].fillna(0,inplace=True)
df.fillna(0,inplace=True)
category_map = {
    50: 'trade',
    60: 'trade',
    40: 'govt',
    70: 'ib'
}

df['Segment'] = df['Obligor_code'].map(category_map)

df = df.drop(['Avg_Invoices_Amount_Till_Date','Avg_Payment_Amount_Till_Date'],axis=1)

df = df.rename(columns={'Till_Date_Avg_Invoices_Amount':'Avg_Invoices_Amount_Till_Date',
                   'Till_Date_Avg_Payment_Amount':'Avg_Payment_Amount_Till_Date'})


logging.info("Saving the processed data as .csv")
# df.to_csv('processed_data/processed.csv',index=False)
df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Processed_Data/processed'+current_year_month_for_file+'.csv',index=False)
df_processed = df.copy()


logging.info('loading gov_trade segment model pkl file')
my_model_trade_gov = pd.read_pickle("s3://twodotseven/automated-pipelines/collections-pipeline/Model_object/gov_trade.pkl")


logging.info('loading ib segment model pkl file')
my_model_ib = pd.read_pickle("s3://twodotseven/automated-pipelines/collections-pipeline/Model_object/ib.pkl")


logging.info("Initializing the model features")
model_features = [
'Invoices_Amount_in_Last1_Month',
 'Months_Since_Recent_Invoice',
 'Invoices_in_Last6_Month',
 'Active_months_in_Last_12_Months',
 'Invoices_in_Last1_Month',
 'Invoices_Amount_in_Last6_Month',
 'Collected_Amount_in_Last1_Month',
 'Outstanding_0_30_days',
 'overdue_30_mom_change_absolute',
 'Avg_Invoices_Amount_Till_Date',
 'Payments_Count_in_Last6_Month',
 'Avg_Payment_Amount_Till_Date',
 'Avg_Invoices_Amount_in_Last1_Month',
]

logging.info("Splitting the data into 2 different dataframe based on the segment")

logging.info("Splitting the data, Trade and Govt segment as one category")
df_trade_gov = df[df['Segment'].isin(['trade','govt'])]

logging.info("Splitting the data, ib segment as one category")
df_ib = df[df['Segment']=='ib']

logging.info("Predicting results for Trade and Govt segment")
final_results_trade_gov = predict_results(df_trade_gov,my_model_trade_gov,model_features)

logging.info("Predicting results for Ib segment")
final_results_ib = predict_results(df_ib,my_model_ib,model_features)

logging.info("Calculating results based on obligor snap level and obligor segment level")
obligor_level_results,obligor_segment_level_results = obligor_snap_level_results(final_results_trade_gov,final_results_ib)

logging.info("Storing the obligor snap level results as .csv")
obligor_level_results.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Results_to_db/obligor_snap_level_results'+current_year_month_for_file+'.csv',index=False)

#Appending current prediticon data
logging.info("Appending the current month prediction to database")
connection = connecting_to_database()
table_name = "customer_collection_forecast"
appending_data_to_db(connection,obligor_level_results,table_name)

# Updating Prev month Actuals
logging.info("Appending the Previous month actual collection to database")
connection = connecting_to_database()
table_name = "customer_collection_forecast"
updating_prev_month_actuals(connection,obligor_level_results,table_name)


logging.info("Storing the obligor segment level results as .csv")
obligor_segment_level_results.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Results_to_db/obligor_segment_level_results'+current_year_month_for_file+'.csv',index=False)

obligor_segment_level_results['recommended_date'] = pd.to_datetime(obligor_segment_level_results['recommended_date'])

logging.info("Calculating extra collected with previous 3 months average extra collected")
final_extra = extra_collected(df)

logging.info("Formatting extra collected to be ready for appending to the DB")
final_ex_df = formatting_extra_collected(final_extra)

logging.info("Saving the extra collected segment month level as .csv")
final_ex_df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Results_to_db/extra_collected'+current_year_month_for_file+'.csv',index=False)


# Appending extra collection to database
logging.info("Appending extra collected to database")
connection = connecting_to_database()
table_name = "segment_exclusion_collection_forecast"
appending_data_to_db(connection,final_ex_df,table_name)

#Updating Previous month extra actual collection to database
logging.info("Appending the Previous month extra actual collection to database")
connection = connecting_to_database()
table_name = "segment_exclusion_collection_forecast"
updating_extra_collection_actual(connection,final_ex_df,table_name)


logging.info("Saving the QC for current month as .csv")
data_df = full_data.copy()
processed_df = df_processed.copy()

#Generating QC Report and Saving in S3 Bucket
connection = connecting_to_database()
final_results_df = generate_qc_report(data_df, processed_df, connection, current_year_month_for_file)


logging.info("Calculating the final prediction with the extra collected")
results = pd.merge(obligor_segment_level_results,final_extra,how='left',on=['recommended_date','segment'])
results['Predicted_Extra_Collected'] = results['Predicted']+results['Extra_Collected']
results['Error_segment_wise'] = (results['Predicted_Extra_Collected']-results['Collected']).abs()/results['Collected']*100

date_wise=results.groupby(['recommended_date'],as_index=False).agg( 
                                                                    Expected = ('expected_payment','sum'),
                                                                    Collected = ('Collected','sum'),
                                                                    Actual_pred = ('Predicted','sum'),
                                                                    Extra_collected = ('Extra_Collected','sum'),
                                                                    Predicted = ('Predicted_Extra_Collected','sum'),
                                                             )

date_wise['Error'] = (date_wise['Predicted']-date_wise['Collected']).abs()/date_wise['Collected']*100
print(date_wise)

logging.info("Saving the final predicted results with extra collected and saving as .csv")
date_wise.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Model_Result/Final_pred_with_extra_collected'+current_year_month_for_file+'.csv',index=False)