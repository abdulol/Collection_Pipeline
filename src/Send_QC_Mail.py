import psycopg2

import numpy as np

import pandas as pd
pd.set_option('display.float_format', '{:,.0f}'.format)

from tqdm import tqdm

from datetime import datetime, timedelta,date

from dateutil.relativedelta import relativedelta

import warnings
warnings.filterwarnings("ignore")
from src.logger import logging

import os
import sys
from io import StringIO

import dill
import pickle
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

import psycopg2

from src.exception import CustomException

# import boto3
# from botocore.exceptions import ClientError

from src.components.qc import null_values,target_label_range,over_paid_percentage#,duplicate_values,
from src.components.qc import row_count_comparision,row_count_comparision_diff#,mean_std,change_in_unique_customer
from src.components.qc import prediction_comparision,collection_comparision

def generate_qc_report(data_df, processed_df, connection, current_year_month_for_file):
    """
    Generate QC report for collections pipeline.

    Parameters
    ----------
    data_df : pd.DataFrame
        Raw/full data used in pipeline
    processed_df : pd.DataFrame
        Processed data after transformations
    connection : object
        Active DB connection
    current_year_month_for_file : str
        Current year-month string for naming output files (e.g. '_2025-09')

    Returns
    -------
    final_results_df : pd.DataFrame
        QC results with checks, thresholds, and statuses
    """

    # Reading back DB tables
    obligor_snap_results = "SELECT * FROM customer_collection_forecast"
    obligor_snap_results_df = pd.read_sql_query(obligor_snap_results, connection)

    extra_collected = "SELECT * FROM segment_exclusion_collection_forecast"
    extra_collected_df = pd.read_sql_query(extra_collected, connection)

    # Make copies for safety
    collection_prediction_df = obligor_snap_results_df.copy()
    extra_collected_df = extra_collected_df.copy()

    # Generating QC checks
    final_results_df = pd.concat([
        null_values(data_df),
        # duplicate_values(data_df),   
        target_label_range(processed_df),
        over_paid_percentage(processed_df),
        row_count_comparision(data_df),
        row_count_comparision_diff(data_df),
        # mean_std(processed_df),
        prediction_comparision(collection_prediction_df, extra_collected_df),
        collection_comparision(collection_prediction_df, extra_collected_df)
        # change_in_unique_customer(data_df)
    ])

    final_results_df = final_results_df.reset_index()

    # Set column names
    final_results_df.columns = ['QC_Checks', 'Value']

    # Remove "-01" suffix from month labels (if present)
    # final_results_df.index = final_results_df.index.str.replace('-01', '')

    # Threshold mapping (dummy values for now)
    
    def get_threshold_mapping(run_date=None):
        """
        Generate dynamic threshold mapping based on run_date.
        If no date is provided, defaults to today's date.
        """

        if run_date is None:
            run_date = pd.to_datetime("today")
        else:
            run_date = pd.to_datetime(run_date)

        # Build dynamic dates in YYYY-MM-DD format (first of month)
        curr_str = run_date.to_period("M").to_timestamp().strftime("%Y-%m-%d")
        prev_str = (run_date - pd.DateOffset(months=1)).to_period("M").to_timestamp().strftime("%Y-%m-%d")
        last_year_str = (run_date - pd.DateOffset(years=1)).to_period("M").to_timestamp().strftime("%Y-%m-%d")

        threshold_mapping = {
            "Number_of_Missing_values(post_date)": 0,
            "Number_of_Missing_values(obligor_code)": 0,
            "Number_of_Missing_values(amount)": 0,
            "Number_of_Missing_values(doc_type)": 0,
            "Number_of_Missing_values(invoice_num)": 0,
            "Number_of_Missing_values(invoice_due_date)": 0,
            "Number_of_Missing_values(client_doc_id)": 0,
            "Target_range": '0-100',
            "Overpaid_count_percantage": 5,
            f"Number_of_records_till_{prev_str}": 0,
            f"Number_of_records_till_{curr_str}": 0,
            f"Number_of_invoice_records_till_{prev_str}": 0,
            f"Number_of_invoice_records_till_{curr_str}": 0,
            f"Number_of_collection_records_till_{prev_str}": 0,
            f"Number_of_collection_records_till_{curr_str}": 0,
            f"Number_of_adjustment_records_till_{prev_str}": 0,
            f"Number_of_adjustment_records_till_{curr_str}": 0,
            # f"Mean_of_expected_payment_adjusted_month_{prev_str}": 2,
            # f"Mean_of_expected_payment_adjusted_month_{curr_str}": 2,
            # "expected_payment_adjusted_Mean_drift": 1,
            # f"Standard_deviation_of_expected_payment_adjusted_month_{prev_str}": 2,
            # f"Standard_deviation_of_expected_payment_adjusted_month_{curr_str}": 2,
            # "expected_payment_adjusted_Standard_deviation_drift": 1,
            f"Prediction_for_current_month_{curr_str}": 0,
            f"Previous_month_prediction_{prev_str}": 0,
            "Monthly_percentage_change": 5,
            "Three_months_rolling_average_of_prediction": 3,
            "Three_months_rolling_average_deviation_of_prediction_with_current_month": 5,
            f"Previous_years_same_month_prediction_{last_year_str}": 5,
            f"Percentage_change_of_{curr_str}_and_{last_year_str}": 10,
            f"Collection_of_{prev_str}": 5,
            # f"Change_of_unique_customers_from_{curr_str}_to_{prev_str}": 5
        }

        return threshold_mapping

    threshold_mapping = get_threshold_mapping()
    
    # Apply thresholds
    final_results_df['Thresholds'] = final_results_df['QC_Checks'].map(threshold_mapping)

     # QC Status function
    def qc_status(row):
        qc_check = row['QC_Checks']
        val = row['Value']
        thr = row['Thresholds']

        if qc_check == "Target_range":
            return "QC Passed" if str(val).strip() == str(thr).strip() else "Needs Attention"

        try:
            val_num = float(str(val).replace("%", "").strip())
            thr_num = float(str(thr).replace("%", "").strip())
            return "QC Passed" if abs(val_num) <= float(thr_num) else "Needs Attention"
        except:
            return "Needs Attention"

    # Apply QC status
    final_results_df['QC_Status'] = final_results_df.apply(qc_status, axis=1)

    # Add QC status
    # final_results_df['QC_Status'] = final_results_df.apply(
    #     lambda row: "Needs Attention" if row['Thresholds'] > row['Value'] else "QC Passed",
    #     axis=1
    # )

    # Save QC report to S3
    output_path = f"s3://twodotseven/automated-pipelines/collections-pipeline/test/QC/QC_Results{current_year_month_for_file}.csv"
    final_results_df.to_csv(output_path, index=False)

    return final_results_df
