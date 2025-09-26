import psycopg2
import numpy as np
import pandas as pd
pd.set_option('display.float_format', '{:,.0f}'.format)

from tqdm import tqdm
from datetime import datetime, timedelta,date
from dateutil.relativedelta import relativedelta

import warnings
warnings.filterwarnings("ignore")


def feature_creation(invoice_data,collection_data,adjustment_data):

    invoice_df = invoice_data.copy()
    collection_df = collection_data.copy()
    adjustment_df = adjustment_data.copy()

    invoice_df = invoice_df.rename(columns={"post_date": "invoice_date", "amount": "invoice_amount"})
    
    invoice_df["invoice_date"] = pd.to_datetime(invoice_df["invoice_date"])
    invoice_df["Invoice_Month"] = invoice_df["invoice_date"].dt.strftime(r"%Y%m")
    invoice_df["Invoice_Month"] = invoice_df["Invoice_Month"].astype("Int64")
    invoice_df["Invoice_Year_Month"] = pd.to_datetime(invoice_df["Invoice_Month"],format='%Y%m')
    invoice_df['Invoice_Year_Month'] = pd.to_datetime(invoice_df['Invoice_Year_Month'])
    
    invoice_df["settlement_date"] = pd.to_datetime(invoice_df["settlement_date"])
    invoice_df["Settlement_Month"] = invoice_df["settlement_date"].dt.strftime(r"%Y%m")
    invoice_df["Settlement_Month"] = invoice_df["Settlement_Month"].astype("Int64")
    
    invoice_df["due_date"] = pd.to_datetime(invoice_df["due_date"],errors="coerce")
    invoice_df["Due_Month"] = invoice_df["due_date"].dt.strftime(r"%Y%m")
    invoice_df["Due_Month"] = invoice_df["Due_Month"].astype("Int64")
    
    invoice_df["invoice_amount"] = invoice_df["invoice_amount"].astype("float32")
    
    ### collection data
    collection_df["post_date"] = pd.to_datetime(collection_df["post_date"])
    collection_df["Repayment_Month"] = collection_df["post_date"].dt.strftime(r"%Y%m")
    collection_df["Repayment_Month"] = collection_df["Repayment_Month"].astype("Int64")
    
    collection_df["settlement_date"] = pd.to_datetime(collection_df["settlement_date"])
    collection_df["Settlement_Month"] = collection_df["settlement_date"].dt.strftime(r"%Y%m")
    collection_df["Settlement_Month"] = collection_df["Settlement_Month"].astype("Int64")
    
    collection_df['due_date'] = pd.to_datetime(collection_df['due_date'])
    collection_df["Due_Month"] = collection_df["due_date"].dt.strftime(r"%Y%m")
    collection_df["Due_Month"] = collection_df["Due_Month"].astype("Int64")
    
    collection_df["amount"] = collection_df["amount"].astype("float32")
    
    ### adjustment data
    adjustment_df['post_date'] = pd.to_datetime(adjustment_df['post_date'])
    adjustment_df["Adjustment_Month"] = adjustment_df["post_date"].dt.strftime(r"%Y%m")
    adjustment_df["Adjustment_Month"] = adjustment_df["Adjustment_Month"].astype("Int64")
    
    adjustment_df['settlement_date'] = pd.to_datetime(adjustment_df['settlement_date'])
    adjustment_df["Settlement_Month"] = adjustment_df["settlement_date"].dt.strftime(r"%Y%m")
    adjustment_df["Settlement_Month"] = adjustment_df["Settlement_Month"].astype("Int64")
    
    adjustment_df['due_date'] = pd.to_datetime(adjustment_df['due_date'])
    adjustment_df["Due_Month"] = adjustment_df["due_date"].dt.strftime(r"%Y%m")
    adjustment_df["Due_Month"] = adjustment_df["Due_Month"].astype("Int64")
    
    adjustment_df["amount"] = adjustment_df["amount"].astype("float32")
    
    
    obligor_snaps = invoice_df.groupby('obligor_code').agg(Min_Invoice_Month=("Invoice_Month", "min")).reset_index()
    
    # end_snap = pd.to_datetime(invoice_df['invoice_date'].max()).strftime(r"%Y%m")
    end_snap = pd.to_datetime(datetime.now()).strftime(r"%Y%m")
    
    obligor_snaps["Max_Invoice_Month"] = int(end_snap)
    
    obligor_snaps["Start_Date"] = pd.to_datetime(obligor_snaps["Min_Invoice_Month"].astype(str) + '01', format=r'%Y%m%d')
    obligor_snaps["End_Date"] = pd.to_datetime(obligor_snaps["Max_Invoice_Month"].astype(str) + '01', format=r'%Y%m%d')
    
    obligor_snaps['Months'] = obligor_snaps.apply(
                lambda row: pd.date_range(start=row['Start_Date'], end=row['End_Date'], freq='MS').strftime(r"%Y%m").tolist(),
                axis=1
            )
    
    obligor_snaps['Month'] = obligor_snaps['Months'].apply(lambda x: list(range(1, len(x) + 1)))
    
    obligor_snap_data_combined = obligor_snaps.explode(['Months', 'Month']).reset_index(drop=True)
    
    
    obligor_snap_data_combined["Obligor"] = obligor_snap_data_combined["obligor_code"]
    obligor_snap_data_combined["Snap"] = obligor_snap_data_combined["Months"].astype('Int64')
    obligor_snap_data_combined = obligor_snap_data_combined[['Obligor', 'Snap', 'Month']]
    
    
    
    df_obligor_snap = obligor_snap_data_combined.copy()
    df_obligor_snap["Snap"] = df_obligor_snap["Snap"].astype("Int64")
    
    
    
    actual_sale = invoice_df.groupby(['obligor_code', 'Invoice_Month'])['invoice_amount'].sum().reset_index(name='Actual_Sale')
    actual_sale["Invoice_Month"] = actual_sale["Invoice_Month"].astype("Int64")
    
    
    obligor_master = pd.merge(
                df_obligor_snap,
                actual_sale, 
                left_on=['Obligor', 'Snap'], 
                right_on=['obligor_code', 'Invoice_Month'], 
                how='left'
            )
    obligor_master["Actual_Sale"].fillna(0, inplace=True)
    
    obligor_master.drop(columns=['obligor_code', 'Invoice_Month'], inplace=True)
    
    
    
    adjustments_created = adjustment_df.groupby(['obligor_code', 'Adjustment_Month'])['amount'].sum().reset_index(name='Adjustments_Created')
    adjustments_created["Adjustment_Month"] = adjustments_created["Adjustment_Month"].astype("Int64")
    
    obligor_master = pd.merge(
                obligor_master,
                adjustments_created,
                left_on=['Obligor', 'Snap'],
                right_on=['obligor_code', 'Adjustment_Month'],
                how='left'
            )
    obligor_master["Adjustments_Created"].fillna(0, inplace=True)
    
    obligor_master.drop(columns=['obligor_code', 'Adjustment_Month'], inplace=True) 
    
    
    repaid_payment = collection_df.groupby(['obligor_code', "Repayment_Month"])["amount"].sum().reset_index(name='Repaid_Payment')
    
    
    obligor_master = pd.merge(
                obligor_master, 
                repaid_payment,
                left_on=["Obligor", "Snap"],
                right_on=['obligor_code', "Repayment_Month"],
                how="left")
    obligor_master["Repaid_Payment"].fillna(0, inplace=True)
    
    obligor_master.drop(columns=['obligor_code', 'Repayment_Month'], inplace=True)
    
    
    
    unique_snaps = obligor_master['Snap'].unique()
    due_invoice_list = []
    
    for snap in tqdm(unique_snaps,desc="Processing Snaps"):
        snap_date = datetime.strptime(f"{snap}01","%Y%m%d")
        start_of_month = snap_date.replace(day=1)
        end_of_month = (start_of_month + relativedelta(months=1)).replace(day=1)
        
        filtered_data = invoice_df[
                    (invoice_df['invoice_date'] < start_of_month) &
                    (invoice_df['due_date'] < end_of_month) &
                    (
                        invoice_df['settlement_date'].isna() | 
                        (invoice_df['settlement_date'] >= start_of_month)
                    )
                ]
        aggregated_data = filtered_data.groupby('obligor_code', as_index=False).agg({
                    'invoice_amount': 'sum'
                }).rename(columns={'invoice_amount': 'Due_Invoice_Amount'})
    
        aggregated_data['Snap'] = snap
    
        due_invoice_list.append(aggregated_data)
        due_invoice = pd.concat(due_invoice_list, ignore_index=True)
    
    obligor_master = pd.merge(
        obligor_master, 
        due_invoice,
        left_on=["Obligor", "Snap"],
        right_on=['obligor_code', "Snap"],
        how="left"
    )
    obligor_master["Due_Invoice_Amount"].fillna(0, inplace=True)
    obligor_master.drop(columns=["obligor_code"], inplace=True)
    
    
    
    unique_snaps = obligor_master['Snap'].unique()
    due_adjustment_list = []
    
    for Snap in tqdm(unique_snaps, desc="Processing Snaps"):
        snap_date = datetime.strptime(f"{Snap}01", "%Y%m%d")
        floor_date = snap_date.replace(day=1)
        ceiling_date = (snap_date + relativedelta(months=1)).replace(day=1)
    
        filtered_data = adjustment_df[
            (adjustment_df['post_date'] < floor_date) &
            (adjustment_df['due_date'].isna() | (adjustment_df['due_date'] < ceiling_date)) &
            (adjustment_df['settlement_date'].isna() | (adjustment_df['settlement_date'] >= floor_date))
        ]
        aggregated_data = (
            filtered_data.groupby('obligor_code', as_index=False)
            .agg(Due_Adjustment_Amount=('amount', 'sum'))
        )
    
        aggregated_data['Snap'] = Snap
        due_adjustment_list.append(aggregated_data)
    due_adjustment = pd.concat(due_adjustment_list, ignore_index=True)
    
    obligor_master = pd.merge(
        obligor_master, 
        due_adjustment,
        left_on=["Obligor", "Snap"],
        right_on=['obligor_code', "Snap"],
        how="left"
    )
    obligor_master["Due_Adjustment_Amount"].fillna(0, inplace=True)
    obligor_master.drop(columns=["obligor_code"], inplace=True)
    
    unique_snaps = obligor_master['Snap'].unique()
    on_account_list = []
    
    for Snap in tqdm(unique_snaps, desc="Processing Snaps for On-Account Collections"):
        snap_date = datetime.strptime(f"{Snap}01", "%Y%m%d")
        floor_date = snap_date.replace(day=1)
        ceiling_date = (snap_date + relativedelta(months=1)).replace(day=1)
    
        filtered_data = collection_df[
            (collection_df['post_date'] < floor_date) &
            (collection_df['due_date'].isna() | (collection_df['due_date'] < ceiling_date)) &
            (collection_df['settlement_date'].isna() | (collection_df['settlement_date'] >= floor_date))
        ]
        aggregated_data = (
            filtered_data.groupby('obligor_code', as_index=False)
            .agg(On_Account_Collection=('amount', 'sum'))
        )
    
        aggregated_data['Snap'] = Snap
        on_account_list.append(aggregated_data)
    on_account = pd.concat(on_account_list, ignore_index=True)
    
    obligor_master = pd.merge(
        obligor_master, on_account,
        left_on=["Obligor", "Snap"],
        right_on=['obligor_code', "Snap"],
        how="left"
    )
    obligor_master["On_Account_Collection"].fillna(0, inplace=True)
    obligor_master.drop(columns=["obligor_code"], inplace=True)
    
    obligor_master["expected_payment_adjusted"] = obligor_master[["Due_Invoice_Amount", "Due_Adjustment_Amount", "On_Account_Collection"]].sum(axis=1)
    obligor_master["expected_payment_adjusted"] = obligor_master["expected_payment_adjusted"]
    obligor_master["expected_payment_adjusted"] = obligor_master["expected_payment_adjusted"].clip(lower=0)


    df = pd.DataFrame(invoice_df)
    
    unique_obligors = df['obligor_code'].unique()
    all_obligor_month_templates = []
    
    for obligor in unique_obligors:
        obligor_specific_data = df[df['obligor_code'] == obligor]
    
        min_date = obligor_specific_data['Invoice_Year_Month'].min()
        max_date = datetime.now()
    
        full_month_range = pd.date_range(start=min_date, end=max_date, freq='MS')
    
        template_for_obligor = pd.DataFrame({
            'obligor_code': obligor,
            'Invoice_Year_Month': full_month_range
        })
        all_obligor_month_templates.append(template_for_obligor)
    
    if all_obligor_month_templates: # Check if the list is not empty
        full_template_df = pd.concat(all_obligor_month_templates, ignore_index=True)
    else:
        full_template_df = pd.DataFrame(columns=['obligor_code', 'Invoice_Year_Month'])
    
    invoice_final_filled_df = pd.merge(full_template_df, df,
                             on=['obligor_code', 'Invoice_Year_Month'], # Merge on these common columns
                             how='left') 
    invoice_final_filled_df = invoice_final_filled_df.sort_values(by=['obligor_code', 'Invoice_Year_Month']).reset_index(drop=True)


    invoice_results = pd.DataFrame()
    
    for i in invoice_final_filled_df['obligor_code'].unique():
        data = invoice_final_filled_df[invoice_final_filled_df['obligor_code']==i]
        
        amount = data.groupby(['obligor_code','Invoice_Year_Month'],as_index=False).agg(No_of_Invoices = ('invoice_num','nunique'),Total_Amount = ('invoice_amount','sum'))
        amount = amount.fillna(0)
        
        amount['Invoices_Till_Date'] = amount['No_of_Invoices'].cumsum()
        amount['Invoices_Amount_Till_Date'] = amount['Total_Amount'].cumsum()
        amount['Avg_Invoices_Amount_Till_Date'] = amount['Invoices_Amount_Till_Date']/amount['Invoices_Till_Date']

        amount['Till_Date_Invoices'] = amount['Invoices_Till_Date'].shift(1)
        amount['Till_Date_Invoices_Amount'] = amount['Invoices_Amount_Till_Date'].shift(1)
        amount['Till_Date_Avg_Invoices_Amount'] = amount['Avg_Invoices_Amount_Till_Date'].shift(1)
        
        amount['Invoices_in_Last1_Month'] = amount['No_of_Invoices'].shift(1)
        amount['Invoices_Amount_in_Last1_Month'] = amount['Total_Amount'].shift(1)
        amount['Avg_Invoices_Amount_in_Last1_Month'] = amount['Invoices_Amount_in_Last1_Month']/amount['Invoices_in_Last1_Month']
        
        amount['Invoices_in_Last3_Month'] = amount.groupby(['obligor_code'])['No_of_Invoices'].shift(1).rolling(3,1).sum().values
        amount['Invoices_Amount_in_Last3_Month'] = amount.groupby(['obligor_code'])['Total_Amount'].shift(1).rolling(3,1).sum().values
        amount['Avg_Invoices_Amount_in_Last3_Month'] = amount['Invoices_Amount_in_Last3_Month']/amount['Invoices_in_Last3_Month']
        
        amount['Invoices_in_Last6_Month'] = amount.groupby(['obligor_code'])['No_of_Invoices'].shift(1).rolling(6,1).sum().values
        amount['Invoices_Amount_in_Last6_Month'] = amount.groupby(['obligor_code'])['Total_Amount'].shift(1).rolling(6,1).sum().values
        amount['Avg_Invoices_Amount_in_Last6_Month'] = amount['Invoices_Amount_in_Last6_Month']/amount['Invoices_in_Last6_Month']
        
        amount['No_Invoice_Months_Flag'] = np.where(amount['No_of_Invoices'] == 0,1,0)
        amount['No_Invoice_Months_Count'] = amount['No_Invoice_Months_Flag'].cumsum().shift()
    
        oldest_date = amount['Invoice_Year_Month'].min()
        amount['Months_Since_Oldest_Invoice']  = ((amount['Invoice_Year_Month'] - oldest_date).dt.days)/31
        amount['Months_Since_Oldest_Invoice'] = amount['Months_Since_Oldest_Invoice'].astype("int")
    
        # amount['Months_Since_Recent_Invoice'] = amount.groupby(['obligor_code', 'Invoices_Till_Date']).cumcount()
        amount['Months_Since_Recent_Invoice_'] = amount.groupby(['obligor_code', 'Invoices_Till_Date']).cumcount()
        amount['Months_Since_Recent_Invoice'] = amount['Months_Since_Recent_Invoice_'].shift()
    

        amount['Invoice_Months_Flag'] = np.where(amount['No_of_Invoices'] == 0,0,1)
        amount['Active_months_in_Last_12_Months'] = amount.groupby(['obligor_code'])['Invoice_Months_Flag'].shift(1).rolling(12,1).sum().values
    
        invoice_results = pd.concat([invoice_results,amount],axis=0)
    
    invoice_results.rename(columns={'obligor_code':'Obligor'},inplace=True)
    
    invoice_results["Snap"] = invoice_results["Invoice_Year_Month"].dt.strftime(r"%Y%m")
    invoice_results["Snap"] = invoice_results["Snap"].astype("Int64")
    
    invoice_results.drop(columns=["Invoice_Year_Month"], inplace=True)
    
    obligor_master = pd.merge(
        obligor_master, 
        invoice_results,
        on=["Obligor", "Snap"],
        how="left"
    )


    payment_df = collection_data.copy()
    
    payment_df = payment_df.rename(columns={"post_date":"Payment_Date","amount":"Payment_Amount"})
    payment_df["Payment_Date"] = pd.to_datetime(payment_df["Payment_Date"])
    
    payment_df["Payment_Month"] = payment_df["Payment_Date"].dt.strftime(r"%Y%m")
    payment_df["Payment_Amount"] = payment_df["Payment_Amount"] * -1
    
    payment_df["Payment_Year_Month"] = pd.to_datetime(payment_df["Payment_Month"],format='%Y%m')
    payment_df['Payment_Year_Month'] = pd.to_datetime(payment_df['Payment_Year_Month'])
    
  
    
    pay_df = pd.DataFrame(payment_df)
    
    unique_obligors = pay_df['obligor_code'].unique()
    
    all_obligor_month_templates = []
    
    for obligor in unique_obligors:
        obligor_specific_data = pay_df[pay_df['obligor_code'] == obligor]
    
        min_date = obligor_specific_data['Payment_Year_Month'].min()
        max_date = datetime.now()
    
        full_month_range = pd.date_range(start=min_date, end=max_date, freq='MS')
    
        template_for_obligor = pd.DataFrame({
            'obligor_code': obligor,
            'Payment_Year_Month': full_month_range
        })
        all_obligor_month_templates.append(template_for_obligor)
    
    if all_obligor_month_templates: # Check if the list is not empty
        full_template_df = pd.concat(all_obligor_month_templates, ignore_index=True)
    else:
        full_template_df = pd.DataFrame(columns=['obligor_code', 'Payment_Year_Month'])
    
    payment_final_filled_df = pd.merge(full_template_df, pay_df,
                             on=['obligor_code', 'Payment_Year_Month'], # Merge on these common columns
                             how='left') 
    payment_final_filled_df = payment_final_filled_df.sort_values(by=['obligor_code', 'Payment_Year_Month']).reset_index(drop=True)


    # payment_final_filled_df['client_doc_id'] = payment_final_filled_df['client_doc_id'].astype('str')
    collection_ = payment_final_filled_df.groupby(['obligor_code','Payment_Year_Month'],as_index=False).agg(No_of_Payments = ('client_doc_id','nunique'),Total_Payment = ('Payment_Amount','sum'))
    collection_['Snap'] = collection_["Payment_Year_Month"].dt.strftime(r"%Y%m")
    collection_['Snap'] = collection_['Snap'].astype("Int64")
    collection_.rename(columns={'Total_Payment':'Payment_Amount'},inplace=True)
    collection_['Payment_Amount'] = collection_['Payment_Amount'].fillna(0)
    
    
    payment_results = pd.DataFrame()
    
    for i in collection_['obligor_code'].unique():
        data = collection_[collection_['obligor_code']==i]
        
        amount = data.groupby(['obligor_code','Payment_Year_Month'],as_index=False).agg(No_of_Payments = ('No_of_Payments','sum'),Total_Payment = ('Payment_Amount','sum'))
        amount = amount.fillna(0)
        
        amount['Payments_Count_Till_Date'] = amount['No_of_Payments'].cumsum()
        amount['Collected_Amount_Till_Date'] = amount['Total_Payment'].cumsum()
        amount['Avg_Payment_Amount_Till_Date'] = amount['Collected_Amount_Till_Date']/amount['Payments_Count_Till_Date']
        
        amount['Till_Payments_Count'] = amount['Payments_Count_Till_Date'].shift(1)
        amount['Till_Date_Collected_Amount'] = amount['Collected_Amount_Till_Date'].shift(1)
        amount['Till_Date_Avg_Payment_Amount'] = amount['Avg_Payment_Amount_Till_Date'].shift(1)

        amount['Payments_Count_in_Last1_Month'] = amount['No_of_Payments'].shift(1)
        amount['Collected_Amount_in_Last1_Month'] = amount['Total_Payment'].shift(1)
        amount['Avg_Payment_Amount_in_Last1_Month'] = amount['Collected_Amount_in_Last1_Month']/amount['Payments_Count_in_Last1_Month']
        
        amount['Payments_Count_in_Last3_Month'] = amount.groupby(['obligor_code'])['No_of_Payments'].shift(1).rolling(3,1).sum().values
        amount['Collected_Amount_in_Last3_Month'] = amount.groupby(['obligor_code'])['Total_Payment'].shift(1).rolling(3,1).sum().values
        amount['Avg_Payment_Amount_in_Last3_Month'] = amount['Collected_Amount_in_Last3_Month']/amount['Payments_Count_in_Last3_Month']
        
        amount['Payments_Count_in_Last6_Month'] = amount.groupby(['obligor_code'])['No_of_Payments'].shift(1).rolling(6,1).sum().values
        amount['Collected_Amount_in_Last6_Month'] = amount.groupby(['obligor_code'])['Total_Payment'].shift(1).rolling(6,1).sum().values
        amount['Avg_Payment_Amount_in_Last6_Month'] = amount['Collected_Amount_in_Last6_Month']/amount['Payments_Count_in_Last6_Month']
        
        amount['No_Payment_Month_Flag'] = np.where(amount['No_of_Payments'] == 0,1,0)
        amount['No_Payment_Months_Count'] = amount['No_Payment_Month_Flag'].cumsum().shift()
    
        oldest_date = amount['Payment_Year_Month'].min()
        amount['Months_Since_Oldest_Payment']  = ((amount['Payment_Year_Month'] - oldest_date).dt.days)/31
        amount['Months_Since_Oldest_Payment'] = amount['Months_Since_Oldest_Payment'].astype('int')
    
        # amount['Months_Since_Recent_Repayment'] = amount.groupby(['obligor_code', 'Payments_Count_Till_Date']).cumcount()
        
        payment_results = pd.concat([payment_results,amount],axis=0)
    
    payment_results.rename(columns={'obligor_code':'Obligor'},inplace=True)
    
    payment_results["Snap"] = payment_results["Payment_Year_Month"].dt.strftime(r"%Y%m")
    payment_results["Snap"] = payment_results["Snap"].astype("Int64")
    
    payment_results.drop(columns=["Payment_Year_Month"], inplace=True)
    
    obligor_master = pd.merge(
        obligor_master, 
        payment_results,
        on=["Obligor", "Snap"],
        how="left"
    )
    
    
    
    
    invoice_final_filled_df['Snap'] = invoice_final_filled_df['Invoice_Year_Month'].dt.strftime(r"%Y%m")   
    
    unique_snaps = invoice_final_filled_df['Snap'].unique()
    Overdue_amount_0_30_days_list = []
    
    for snap in tqdm(unique_snaps,desc="Processing Snaps"):
        snap_date = datetime.strptime(f"{snap}01","%Y%m%d")
        start_of_month = snap_date.replace(day=1)
        end_of_month = (start_of_month + relativedelta(months=1)).replace(day=1)
    
        invoice_final_filled_df['delay_days'] = (snap_date-invoice_final_filled_df['due_date']).dt.days
        
        filtered_data = invoice_final_filled_df[
                    (invoice_final_filled_df['delay_days']>=0) & (invoice_final_filled_df['delay_days']<=30) &
                    (invoice_final_filled_df['invoice_date'] < start_of_month) &
                    (
                        invoice_final_filled_df['settlement_date'].isna() | 
                        (invoice_final_filled_df['settlement_date'] >= start_of_month)
                    )
                ]
        aggregated_data = filtered_data.groupby('obligor_code', as_index=False).agg({
                    'invoice_amount': 'sum'
                }).rename(columns={'invoice_amount': 'Outstanding_0_30_days'})
    
        aggregated_data['Snap'] = snap
    
        Overdue_amount_0_30_days_list.append(aggregated_data)
    Overdue_amount_0_30_days = pd.concat(Overdue_amount_0_30_days_list, ignore_index=True)
    
    
    Overdue_amount_0_30_days['Snap'] = Overdue_amount_0_30_days['Snap'].astype('Int64')
    
    obligor_master = pd.merge(
        obligor_master, 
        Overdue_amount_0_30_days,
        left_on=["Obligor", "Snap"],
        right_on=['obligor_code', "Snap"],
        how="left"
    )
    # obligor_master["Overdue_amount_0_30_days"].fillna(0, inplace=True)
    obligor_master.drop(columns=["obligor_code"], inplace=True)
    
    
    
    invoice_final_filled_df['Snap'] = invoice_final_filled_df['Invoice_Year_Month'].dt.strftime(r"%Y%m")   
    
    unique_snaps = invoice_final_filled_df['Snap'].unique()
    Overdue_amount_GT30_days_list = []
    
    for snap in tqdm(unique_snaps,desc="Processing Snaps"):
        snap_date = datetime.strptime(f"{snap}01","%Y%m%d")
        start_of_month = snap_date.replace(day=1)
        end_of_month = (start_of_month + relativedelta(months=1)).replace(day=1)
    
        invoice_final_filled_df['delay_days'] = (snap_date-invoice_final_filled_df['due_date']).dt.days
        
        filtered_data = invoice_final_filled_df[
                    (invoice_final_filled_df['delay_days']>30) &
                    (invoice_final_filled_df['invoice_date'] < start_of_month) &
                    (
                        invoice_final_filled_df['settlement_date'].isna() | 
                        (invoice_final_filled_df['settlement_date'] >= start_of_month)
                    )
                ]
        aggregated_data = filtered_data.groupby('obligor_code', as_index=False).agg({
                    'invoice_amount': 'sum'
                }).rename(columns={'invoice_amount': 'Overdue_amount_GT30_days'})
    
        aggregated_data['Snap'] = snap
    
        # print(snap_date)
        # display(filtered_data)
        Overdue_amount_GT30_days_list.append(aggregated_data)
    Overdue_amount_GT30_days = pd.concat(Overdue_amount_GT30_days_list, ignore_index=True)
    
    
    Overdue_amount_GT30_days['Snap'] = Overdue_amount_GT30_days['Snap'].astype('Int64')
    
    obligor_master = pd.merge(
        obligor_master, 
        Overdue_amount_GT30_days,
        left_on=["Obligor", "Snap"],
        right_on=['obligor_code', "Snap"],
        how="left"
    )
    # obligor_master["Overdue_amount_0_60_days"].fillna(0, inplace=True)
    obligor_master.drop(columns=["obligor_code"], inplace=True)


    overdue_results = pd.DataFrame()
    
    for i in obligor_master['Obligor'].unique():
        
        data = obligor_master[obligor_master['Obligor']==i]
        
        data['Overdue_amount_GT30_days_shift'] = data['Overdue_amount_GT30_days'].shift(1)
        data['overdue_30_mom_change'] = data['Overdue_amount_GT30_days'] - data['Overdue_amount_GT30_days_shift'] 
        data['overdue_30_mom_change_absolute'] = data['overdue_30_mom_change'].abs()
        data['overdue_30_pct_change'] = data['overdue_30_mom_change']/data['Overdue_amount_GT30_days_shift']
        data['overdue_30_pct_change_shift1'] = data['overdue_30_pct_change'].shift(1)
        data['overdue_30_pct_change_shift2'] = data['overdue_30_pct_change'].shift(2)
        data['overdue_risk_flag_30'] = np.where(((data['overdue_30_pct_change_shift1'] > 0) & (data['overdue_30_pct_change_shift2'] > 0)),1,0)
    
        overdue_results = pd.concat([overdue_results,data],axis=0)


    overdue_results['Percentage'] = overdue_results['Repaid_Payment']/overdue_results['expected_payment_adjusted']*100
    overdue_results['Percentage'] = overdue_results['Percentage'].replace([np.inf, -np.inf], 0)
    overdue_results['Percentage'] = overdue_results['Percentage'].fillna(0)
    overdue_results['Percentage'] = overdue_results['Percentage'].abs()
    overdue_results['Target_label'] = np.where(overdue_results['Percentage']>=100,100,overdue_results['Percentage'])
    overdue_results['Target_label'] = overdue_results['Target_label'].astype('int')

    return overdue_results