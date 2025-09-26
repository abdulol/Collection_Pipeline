import numpy as np
import pandas as pd

from datetime import datetime, timedelta,date
from dateutil.relativedelta import relativedelta

import warnings
warnings.filterwarnings("ignore")


def null_values(raw_data):
    df = raw_data.copy()

    post_date_null = df['post_date'].isnull().sum()
    obligor_code_null = df['obligor_code'].isnull().sum()
    amount_null = df['amount'].isnull().sum()
    doc_type_null = df['doc_type'].isnull().sum()

    invoice_df = df[df['doc_type']=='INVOICE']
    collection_df = df[df['doc_type']=='COLLECTION']
    
    invoice_num_null = invoice_df['invoice_num'].isnull().sum()
    invoice_due_date_null = invoice_df['due_date'].isnull().sum()
    client_doc_id_null = collection_df['client_doc_id'].isnull().sum()

    data_list = post_date_null,obligor_code_null,amount_null,doc_type_null,invoice_num_null,invoice_due_date_null,client_doc_id_null

    result_df = pd.DataFrame(data_list,columns=['Value'],index=[
                                                                'Number_of_Missing_values(post_date)',
                                                                'Number_of_Missing_values(obligor_code)',
                                                                'Number_of_Missing_values(amount)',
                                                                'Number_of_Missing_values(doc_type)',
                                                                'Number_of_Missing_values(invoice_num)',
                                                                'Number_of_Missing_values(invoice_due_date)',
                                                                'Number_of_Missing_values(client_doc_id)',                                                 
    ])
    return result_df


# def duplicate_values(raw_data):
#     data_df = raw_data.copy()

#     col_req_df = data_df[['invoice_num','client_doc_id','obligor_code','settlement_date', 'post_date', 'due_date','amount','doc_type']]
#     col_req_df = col_req_df.dropna()
    
#     number_of_duplicates = col_req_df[['invoice_num','client_doc_id','obligor_code','settlement_date', 'post_date', 'due_date','amount','doc_type']].duplicated().sum()

#     data_list = [number_of_duplicates]
#     result_df = pd.DataFrame(data_list,columns=['Value'],index=['Duplicate_records'])
    
#     return result_df

def target_label_range(processed_data):
    processed_data_df = processed_data.copy()

    min_target = processed_data_df['Target_label'].min()
    max_target = processed_data_df['Target_label'].max()

    target_range = str(min_target)+'-'+str(max_target)

    data_list = [target_range]
    result_df = pd.DataFrame(data_list,columns=['Value'],index=['Target_range'])

    return result_df

def over_paid_percentage(processed_data):
    processed_data_df = processed_data.copy()

    total_number_of_records = processed_data_df['Target_label'].count()

    target_percent_greater_than_100 = processed_data_df[processed_data_df['Percentage']>100]
    total_number_of_records_percent_greater_than_100 = target_percent_greater_than_100['Target_label'].count()

    overpaid_percentage = str(round((total_number_of_records_percent_greater_than_100/total_number_of_records)*100,2))+"%"

    data_list = [overpaid_percentage]
    result_df = pd.DataFrame(data_list,columns=['Value'],index=['Overpaid_count_percantage'])
    
    return result_df
    
    
def row_count_comparision(raw_data):

    data_df = raw_data.copy()

    data_df["post_date"] = pd.to_datetime(data_df["post_date"])
    data_df["Post_Month"] = data_df["post_date"].dt.strftime(r"%Y%m")
    data_df["Post_Month"] = data_df["Post_Month"].astype("Int64")
    data_df["Post_Month_Day"] = pd.to_datetime(data_df["Post_Month"],format='%Y%m')

    row_count_group = data_df.groupby(['Post_Month_Day'],as_index=False).agg(Count_of_Records = ('Post_Month_Day','count'))
    row_count_group['Number_of_Records_till_date'] = row_count_group['Count_of_Records'].cumsum()
    
    diff_in_records = row_count_group[:-1]

    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

    previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
    previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

    previous_to_previous_year_months_offset = pd.to_datetime(previous_year_months) - pd.DateOffset(months=1)
    previous_to_previous_year_months = previous_to_previous_year_months_offset.date().strftime('%Y-%m-%d')
    
    count_till_date = diff_in_records[diff_in_records['Post_Month_Day']==previous_year_months]['Number_of_Records_till_date'].item()
    previous_month_count = diff_in_records[diff_in_records['Post_Month_Day']==previous_to_previous_year_months]['Number_of_Records_till_date'].item()

    row_count_group_invoice = data_df[data_df['doc_type']=='INVOICE'].groupby(['Post_Month_Day'],as_index=False).agg(Count_of_Records = ('Post_Month_Day','count'))
    row_count_group_invoice['Number_of_Records_till_date_invoice'] = row_count_group_invoice['Count_of_Records'].cumsum()

    count_till_date_invoice = row_count_group_invoice[row_count_group_invoice['Post_Month_Day']==previous_year_months]['Number_of_Records_till_date_invoice'].item()
    previous_month_count_invoice = row_count_group_invoice[row_count_group_invoice['Post_Month_Day']==previous_to_previous_year_months]['Number_of_Records_till_date_invoice'].item()

    row_count_group_collection = data_df[data_df['doc_type']=='COLLECTION'].groupby(['Post_Month_Day'],as_index=False).agg(Count_of_Records = ('Post_Month_Day','count'))
    row_count_group_collection['Number_of_Records_till_date_invoice'] = row_count_group_collection['Count_of_Records'].cumsum()

    count_till_date_collection = row_count_group_collection[row_count_group_collection['Post_Month_Day']==previous_year_months]['Number_of_Records_till_date_invoice'].item()
    previous_month_count_collection = row_count_group_collection[row_count_group_collection['Post_Month_Day']==previous_to_previous_year_months]['Number_of_Records_till_date_invoice'].item()

    row_count_group_adjustment = data_df[data_df['doc_type']=='MISC'].groupby(['Post_Month_Day'],as_index=False).agg(Count_of_Records = ('Post_Month_Day','count'))
    row_count_group_adjustment['Number_of_Records_till_date_invoice'] = row_count_group_adjustment['Count_of_Records'].cumsum()

    count_till_date_adjustment = row_count_group_adjustment[row_count_group_adjustment['Post_Month_Day']==previous_year_months]['Number_of_Records_till_date_invoice'].item()
    previous_month_count_adjustment = row_count_group_adjustment[row_count_group_adjustment['Post_Month_Day']==previous_to_previous_year_months]['Number_of_Records_till_date_invoice'].item()

    data_list = [count_till_date,previous_month_count,count_till_date_invoice,previous_month_count_invoice,count_till_date_collection,previous_month_count_collection,count_till_date_adjustment,previous_month_count_adjustment]

    result_df = pd.DataFrame(data_list,columns=['Value'],index=[
                                                                'Number_of_records_till_'+previous_year_months,
                                                                'Number_of_records_till_'+previous_to_previous_year_months,
                                                                'Number_of_invoice_records_till_'+previous_year_months,
                                                                'Number_of_invoice_records_till_'+previous_to_previous_year_months,
                                                                'Number_of_collection_records_till_'+previous_year_months,
                                                                'Number_of_collection_records_till_'+previous_to_previous_year_months,
                                                                'Number_of_adjustment_records_till_'+previous_year_months,
                                                                'Number_of_adjustment_records_till_'+previous_to_previous_year_months,
                                                                ])
    
    return result_df

def row_count_comparision_diff(raw_data):

    data_df = raw_data.copy()
    data_df["post_date"] = pd.to_datetime(data_df["post_date"])
    data_df["Post_Month"] = data_df["post_date"].dt.strftime(r"%Y%m").astype("Int64")
    data_df["Post_Month_Day"] = pd.to_datetime(data_df["Post_Month"], format='%Y%m')

    # Group and cumulative count
    row_count_group = data_df.groupby(['Post_Month_Day'], as_index=False).agg(Count_of_Records=('Post_Month_Day','count'))
    row_count_group['Number_of_Records_till_date'] = row_count_group['Count_of_Records'].cumsum()
    
    diff_in_records = row_count_group[:-1]

    # Dates
    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp()
    previous_month = current_month_date - pd.DateOffset(months=1)
    prev_to_prev_month = current_month_date - pd.DateOffset(months=2)

    # Compute differences instead of absolute counts
    count_diff = diff_in_records.loc[diff_in_records['Post_Month_Day'] == previous_month, 'Number_of_Records_till_date'].item() - \
                 diff_in_records.loc[diff_in_records['Post_Month_Day'] == prev_to_prev_month, 'Number_of_Records_till_date'].item()

    # Repeat for doc_type subsets
    def diff_count_for_doc(doc_type):
        temp_df = data_df[data_df['doc_type'] == doc_type].groupby(['Post_Month_Day'], as_index=False).agg(Count_of_Records=('Post_Month_Day','count'))
        temp_df['Number_of_Records_till_date'] = temp_df['Count_of_Records'].cumsum()
        temp_df = temp_df[:-1]  # exclude last month if needed
        return temp_df.loc[temp_df['Post_Month_Day'] == previous_month, 'Number_of_Records_till_date'].item() - \
               temp_df.loc[temp_df['Post_Month_Day'] == prev_to_prev_month, 'Number_of_Records_till_date'].item()

    count_diff_invoice = diff_count_for_doc('INVOICE')
    count_diff_collection = diff_count_for_doc('COLLECTION')
    count_diff_adjustment = diff_count_for_doc('MISC')

    # Prepare result
    data_list = [count_diff, count_diff_invoice, count_diff_collection, count_diff_adjustment]
    result_df = pd.DataFrame(data_list, columns=['Value'], index=[
        f'Number_of_records_diff_{prev_to_prev_month.date()}_to_{previous_month.date()}',
        f'Number_of_invoice_records_diff_{prev_to_prev_month.date()}_to_{previous_month.date()}',
        f'Number_of_collection_records_diff_{prev_to_prev_month.date()}_to_{previous_month.date()}',
        f'Number_of_adjustment_records_diff_{prev_to_prev_month.date()}_to_{previous_month.date()}',
    ])

    return result_df


# def mean_std(processed_data):
#     processed_data_df = processed_data.copy()

#     selected_column_df = processed_data_df[['Snap','expected_payment_adjusted']]
#     mean_std_df = selected_column_df.groupby(['Snap'],as_index=False).agg(mean = ('expected_payment_adjusted','mean'),
#                                                             Standard_deviation = ('expected_payment_adjusted','std'))

#     mean_std_df['current_month_mean'] = mean_std_df['mean']
#     mean_std_df['previous_month_mean'] = mean_std_df['current_month_mean'].shift(1)
#     mean_std_df['mean_drift_%'] = (mean_std_df['current_month_mean']-mean_std_df['previous_month_mean'])/mean_std_df['previous_month_mean']*100

#     mean_std_df['current_month_standard_deviation'] = mean_std_df['Standard_deviation']
#     mean_std_df['previous_month_standard_deviation'] = mean_std_df['current_month_standard_deviation'].shift(1)
#     mean_std_df['std_drift_%'] = (mean_std_df['current_month_standard_deviation']-mean_std_df['previous_month_standard_deviation'])/mean_std_df['previous_month_standard_deviation']*100

#     mean_std_df["Snap_Month_day"] = pd.to_datetime(mean_std_df["Snap"],format='%Y%m')

#     todays_date = pd.to_datetime('today')
#     current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

#     previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
#     previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

#     previous_to_previous_year_months_offset = pd.to_datetime(previous_year_months) - pd.DateOffset(months=1)
#     previous_to_previous_year_months = previous_to_previous_year_months_offset.date().strftime('%Y-%m-%d')

#     mean_till_date = mean_std_df[mean_std_df['Snap_Month_day']==previous_year_months]['mean'].item()
#     previous_month_mean = mean_std_df[mean_std_df['Snap_Month_day']==previous_to_previous_year_months]['mean'].item()

#     std_till_date = mean_std_df[mean_std_df['Snap_Month_day']==previous_year_months]['Standard_deviation'].item()
#     previous_month_std = mean_std_df[mean_std_df['Snap_Month_day']==previous_to_previous_year_months]['Standard_deviation'].item()

#     mean_drift = mean_std_df[mean_std_df['Snap_Month_day']==previous_year_months]['mean_drift_%'].item()
#     std_drift = mean_std_df[mean_std_df['Snap_Month_day']==previous_year_months]['std_drift_%'].item()

#     data_list = [mean_till_date,previous_month_mean,str(round(mean_drift,2))+"%",std_till_date,previous_month_std,str(round(std_drift,2))+"%"]

#     result_df = pd.DataFrame(data_list,columns=['Value'],index=[
#                                                                 'Mean_of_expected_payment_adjusted_month_'+previous_year_months,
#                                                                 'Mean_of_expected_payment_adjusted_month_'+previous_to_previous_year_months,
#                                                                 'expected_payment_adjusted_Mean_drift',
#                                                                 'Standard_deviation_of_expected_payment_adjusted_month_'+previous_year_months,
#                                                                 'Standard_deviation_of_expected_payment_adjusted_month_'+previous_to_previous_year_months,
#                                                                 'expected_payment_adjusted_Standard_deviation_drift',
#     ])
    
#     return result_df

# def change_in_unique_customer(raw_data):
#     df = raw_data.copy()

#     df["post_date"] = pd.to_datetime(df["post_date"])
#     df["post_date_Month"] = df["post_date"].dt.strftime(r"%Y%m")
#     df["post_date_Month"] = df["post_date_Month"].astype("Int64")
#     df["Post_date_Year_Month"] = pd.to_datetime(df["post_date_Month"],format='%Y%m')
#     unique_obligor_count = df.groupby(['Post_date_Year_Month'],as_index=False).agg(number_of_unique_obligor = ('obligor_code','nunique'))
#     # print(unique_obligor_count)
#     unique_obligor_count['number_of_unique_obligor_shift'] = unique_obligor_count['number_of_unique_obligor'].shift(1)

#     unique_obligor_count['change_in_unique_customers'] = (unique_obligor_count['number_of_unique_obligor']-unique_obligor_count['number_of_unique_obligor_shift'])/unique_obligor_count['number_of_unique_obligor_shift']*100

#     todays_date = pd.to_datetime('today')
#     current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

#     previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
#     previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

#     previous_to_previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=2)
#     previous_to_previous_year_months = previous_to_previous_year_months_offset.date().strftime('%Y-%m-%d')

#     previous_month_change = unique_obligor_count[unique_obligor_count['Post_date_Year_Month']==previous_year_months]['change_in_unique_customers'].item()

#     data_list = [str(round(previous_month_change,2))+"%"]
#     result_df = pd.DataFrame(data_list,columns=['Value'],index=['Change_of_unique_customers_from_'+previous_year_months+'_to_'+previous_to_previous_year_months])
    
#     return result_df


def prediction_comparision(collection_prediction_data,exclusion_data):

    df1 = collection_prediction_data.copy()
    df2 = exclusion_data.copy()

    df1['recommended_date'] = pd.to_datetime(df1['recommended_date'])
    df2['recommended_date'] = pd.to_datetime(df2['recommended_date'])

    prediction_df = df1.groupby(['recommended_date'],as_index=False).agg(pred_collection = ('predicted_collection','sum'))
    exclusion_df = df2.groupby(['recommended_date'],as_index=False).agg(exclusion = ('predicted_collection','sum'))
    
    prediction_df.sort_values(by='recommended_date',ascending=True,inplace=True)
    exclusion_df.sort_values(by='recommended_date',ascending=True,inplace=True)

    prediction_results_df = pd.merge(prediction_df,exclusion_df,how='left',on='recommended_date')
    prediction_results_df = prediction_results_df.fillna(0)
    
    prediction_results_df['Total_Prediction'] = prediction_results_df['pred_collection']+prediction_results_df['exclusion']
    prediction_results_df['Previous_Month_Total_Prediction'] = prediction_results_df['Total_Prediction'].shift(1)
    prediction_results_df['monthly_change'] = (prediction_results_df['Total_Prediction']-prediction_results_df['Previous_Month_Total_Prediction'])/prediction_results_df['Previous_Month_Total_Prediction']*100
    
    prediction_results_df['Three_months_rolling_mean'] = prediction_results_df['Total_Prediction'].rolling(window=3).mean()
    prediction_results_df['Three_months_rolling_mean_shift'] = prediction_results_df['Three_months_rolling_mean'].shift(1)
    prediction_results_df['Three_months_rolling_avg_deviation'] = (prediction_results_df['Previous_Month_Total_Prediction']-prediction_results_df['Three_months_rolling_mean_shift'])/prediction_results_df['Three_months_rolling_mean_shift']*100

    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

    previous_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
    previous_months = previous_months_offset.date().strftime('%Y-%m-%d')

    previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(years=1)
    previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

    current_month_prediction = prediction_results_df[prediction_results_df['recommended_date']==current_month_date]['Total_Prediction'].item()
    previous_month_prediction = prediction_results_df[prediction_results_df['recommended_date']==current_month_date]['Previous_Month_Total_Prediction'].item()
    monthly_percentage_change = prediction_results_df[prediction_results_df['recommended_date']==current_month_date]['monthly_change'].item()

    three_months_rolling_average = prediction_results_df[prediction_results_df['recommended_date']==current_month_date]['Three_months_rolling_mean_shift'].item()
    three_months_rolling_average_deviation = prediction_results_df[prediction_results_df['recommended_date']==current_month_date]['Three_months_rolling_avg_deviation'].item()

    previous_year_month_prediction = prediction_results_df[prediction_results_df['recommended_date']==previous_year_months]['Total_Prediction'].item()

    percentage_change = (current_month_prediction-previous_year_month_prediction)/previous_year_month_prediction*100

    data_list = [current_month_prediction,previous_month_prediction,str(round(monthly_percentage_change,2))+"%",three_months_rolling_average,str(round(three_months_rolling_average_deviation,2))+"%",previous_year_month_prediction,str(round(percentage_change,2))+"%"]

    result_df = pd.DataFrame(data_list,columns=['Value'],index=[
                                                                'Prediction_for_current_month_'+current_month_date,
                                                                'Previous_month_prediction_'+previous_months,
                                                                'Monthly_percentage_change',
                                                                'Three_months_rolling_average_of_prediction',
                                                                'Three_months_rolling_average_deviation_of_prediction_with_current_month',
                                                                'Previous_years_same_month_prediction_'+previous_year_months,
                                                                'Percentage_change_of_'+current_month_date+'_and_'+previous_year_months,
    ])
    
    return result_df


def collection_comparision(collection_prediction_data,exclusion_data):

    df1 = collection_prediction_data.copy()
    df2 = exclusion_data.copy()

    df1['recommended_date'] = pd.to_datetime(df1['recommended_date'])
    df2['recommended_date'] = pd.to_datetime(df2['recommended_date'])

    actual_collection_df = df1.groupby(['recommended_date'],as_index=False).agg(actual_collection = ('actual_collection_adjusted','sum'))
    exclusion_collection_df = df2.groupby(['recommended_date'],as_index=False).agg(exclusion_collection = ('actual_collection','sum'))
    
    actual_collection_df.sort_values(by='recommended_date',ascending=True,inplace=True)
    exclusion_collection_df.sort_values(by='recommended_date',ascending=True,inplace=True)
    
    collection_results_df = pd.merge(actual_collection_df,exclusion_collection_df,how='left',on='recommended_date')
    collection_results_df = collection_results_df.fillna(0)
    
    collection_results_df['Total_Collection'] = collection_results_df['actual_collection']
    # +collection_results_df['exclusion_collection']

    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

    previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
    previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

    previous_month_collection = collection_results_df[collection_results_df['recommended_date']==previous_year_months]['Total_Collection'].item()

    data_list = [previous_month_collection]
    result_df = pd.DataFrame(data_list,columns=['Value'],index=['Collection_of_'+previous_year_months,])
    
    return result_df
