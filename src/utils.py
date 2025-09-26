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

import numpy as np 
import pandas as pd
import dill
import pickle
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

import psycopg2

import warnings
warnings.filterwarnings("ignore")

from src.exception import CustomException

def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def obligor_snap_level_results(trade_gov_results,ib_results):

    final_results = pd.concat([trade_gov_results,ib_results])
    final_results['Repaid_Payment'] = final_results['Repaid_Payment']*-1

    final_results = final_results.groupby(['Segment','Obligor','Snap','Repaid_Payment'],as_index=False).agg(expected_payment = ('expected_payment_adjusted','sum'),predicted = ('predictions_expected_payment_adjusted','sum'))

    final_results['predicted_probability'] = final_results['predicted']/final_results['expected_payment']
    final_results = final_results.fillna(0)
    final_results = final_results.replace([np.inf,-np.inf],0)

    final_results['Decile'] = pd.cut(final_results['predicted_probability'], bins=10, labels=False) + 1

    final_results['risk'] = np.where(final_results['Decile'].isin([1, 2, 3]), "HIGH",
                        np.where(final_results['Decile'].isin([4, 5, 6, -1]), "MEDIUM", "LOW"))

    print(final_results['risk'].value_counts())

    final_results['recommended_date'] = pd.to_datetime(final_results['Snap'],format='%Y%m')

    final_results['actual_collection'] = np.nan

    final_results.rename(columns={'Repaid_Payment':'actual_collection_adjusted'},inplace=True)

    final_results = final_results.drop(columns='Snap')

    final_results.columns = ['segment','obligor_code','actual_collection_adjusted','expected_payment','predicted_collection','predicted_probability','decile','risk','recommended_date','actual_collection']

    final_results = final_results[['segment','obligor_code','expected_payment','predicted_probability','decile','predicted_collection','risk','recommended_date','actual_collection','actual_collection_adjusted']]

    final_results['segment'] = final_results['segment'].str.upper()

    # Identify current and previous month
    first_day_current_month = pd.to_datetime('today').to_period('M').to_timestamp()
    first_day_prev_month = (pd.to_datetime('today') - pd.DateOffset(months=1)).to_period('M').to_timestamp()

    # Step 1: For current month → no actuals yet
    final_results.loc[ 
        final_results['recommended_date'] == first_day_current_month,
        ['actual_collection', 'actual_collection_adjusted']
    ] = [np.nan, 0]

    # Step 2: For previous month → update with actuals
    final_results.loc[
        final_results['recommended_date'] == first_day_prev_month,
        'actual_collection'
    ] = final_results.loc[
        final_results['recommended_date'] == first_day_prev_month,
        'actual_collection_adjusted'
    ]

    # final_results['actual_collection_adjusted'] = np.where(final_results['recommended_date']=='2025-09-01',0,final_results['actual_collection_adjusted'])

    grouped_df = final_results.groupby(['recommended_date','segment'],as_index=False).agg(expected_payment = ('expected_payment','sum'),
                                                              Predicted = ('predicted_collection','sum'),
                                                              Collected = ('actual_collection_adjusted','sum')
                                                             )

    return final_results,grouped_df


def extra_collected(df):
    df = df.copy()

    # Step 1: Handle NaNs
    df['Repaid_Payment'].fillna(0, inplace=True)
    df.fillna(-99, inplace=True)

    # Step 2: Flip repayment sign
    df['Repaid_Payment'] = df['Repaid_Payment'] * -1

    # Step 3: Extra calculation
    df['Extra'] = df['Repaid_Payment'] - df['expected_payment_adjusted']

    # Step 4: Extra Collected = only the surplus
    df['Extra_Collected'] = np.where(df['Extra'] <= 0, 0, df['Extra'])

    # Step 5: Extra Actual = full repayment if surplus exists
    df['Extra_Actual'] = np.where(df['Extra'] > 0, df['Repaid_Payment'], 0)

    df['expected_amount'] = np.where(df['Extra'] > 0, df['expected_payment_adjusted'], 0)

    # Step 6: Aggregate at Segment + Snap level
    df_extra_col = (
        df.groupby(['Segment','Snap'], as_index=False)
          .agg(extra_col=('Extra_Collected','sum'),
               extra_actual=('Extra_Actual','sum'),
               extra_expected=('expected_amount','sum'))
          .sort_values(by=['Snap'])
    )

    # Split by segment
    ext_govt = df_extra_col[df_extra_col['Segment']=='govt']
    ext_ib = df_extra_col[df_extra_col['Segment']=='ib']
    ext_trade = df_extra_col[df_extra_col['Segment']=='trade']

    # Rolling mean + shift only for Extra_Collected
    for seg, col_prefix in [(ext_govt,'govt'), (ext_ib,'ib'), (ext_trade,'trade')]:
        seg[f'extra_col_{col_prefix}_3a'] = seg['extra_col'].rolling(window=3).mean()
        seg[f'extra_col_{col_prefix}_3a_shift'] = seg[f'extra_col_{col_prefix}_3a'].shift(1)

    # Merge
    a1 = pd.merge(ext_govt, ext_ib, on=['Snap'], how='left')
    a2 = pd.merge(a1, ext_trade, on=['Snap'], how='left')

    # Keep only needed columns
    final_ext_col = a2[
        [
            'Snap',
            'extra_col_x','extra_col_y','extra_col',  # collected
            'extra_actual_x','extra_actual_y','extra_actual',  # actual
            'extra_expected_x','extra_expected_y','extra_expected', # expected
            'extra_col_govt_3a_shift','extra_col_ib_3a_shift','extra_col_trade_3a_shift'
        ]
    ]

    # Rename for clarity
    final_ext_col.columns = [
        'Snap',
        'extra_col_gov','extra_col_ib','extra_col_trade',
        'extra_actual_gov','extra_actual_ib','extra_actual_trade',
        'extra_expected_gov','extra_expected_ib','extra_expected_trade',
        'extra_col_govt_3a_shift','extra_col_ib_3a_shift','extra_col_trade_3a_shift'
    ]

    extra_df = final_ext_col.copy()

    # ---- Final dfs per segment ----
    # GOVT
    extra_df_gov = extra_df[['Snap','extra_col_govt_3a_shift','extra_col_gov','extra_expected_gov']]
    extra_df_gov['recommended_date'] = pd.to_datetime(extra_df_gov['Snap'], format='%Y%m')
    extra_df_gov.drop(columns='Snap', inplace=True)
    extra_df_gov['segment'] = 'GOVT'
    extra_df_gov.rename(columns={
        'extra_col_govt_3a_shift':'Extra_Collected',
        'extra_col_gov':'actual_collection',
        'extra_expected_gov':'expected_amount'
    }, inplace=True)

    # IB
    extra_df_ib = extra_df[['Snap','extra_col_ib_3a_shift','extra_col_ib','extra_expected_ib']]
    extra_df_ib['recommended_date'] = pd.to_datetime(extra_df_ib['Snap'], format='%Y%m')
    extra_df_ib.drop(columns='Snap', inplace=True)
    extra_df_ib['segment'] = 'IB'
    extra_df_ib.rename(columns={
        'extra_col_ib_3a_shift':'Extra_Collected',
        'extra_col_ib':'actual_collection',
        'extra_expected_ib':'expected_amount'
    }, inplace=True)

    # TRADE
    extra_df_trade = extra_df[['Snap','extra_col_trade_3a_shift','extra_col_trade','extra_expected_trade']]
    extra_df_trade['recommended_date'] = pd.to_datetime(extra_df_trade['Snap'], format='%Y%m')
    extra_df_trade.drop(columns='Snap', inplace=True)
    extra_df_trade['segment'] = 'TRADE'
    extra_df_trade.rename(columns={
        'extra_col_trade_3a_shift':'Extra_Collected',
        'extra_col_trade':'actual_collection',
        'extra_expected_trade':'expected_amount'
    }, inplace=True)

    # Final concatenated output
    final_extra = pd.concat([extra_df_gov, extra_df_ib, extra_df_trade])

    # --- NEW PART: Set Extra_Actual = 0 for current month ---
    first_day_current_month = pd.to_datetime(datetime.today().strftime("%Y-%m-01"))
    final_extra.loc[
        final_extra['recommended_date'] == first_day_current_month,
        'actual_collection'
    ] = 0

    return final_extra


def formatting_extra_collected(final_extra):

    final_extra["recommended_date"] = pd.to_datetime(final_extra["recommended_date"])
    final_extra["yyyymm"] = final_extra["recommended_date"].dt.strftime(r"%Y%m")
    final_extra["exclusion"] = "EXTRA_RECEIVED" 
    final_extra["predicted_collection"] = final_extra["Extra_Collected"]

    extra_collected_exclusions_df = final_extra[["yyyymm","exclusion","expected_amount","actual_collection","predicted_collection","recommended_date","segment"]]


    # ---------------------------------------------------
    # Step 1: Get pipeline run date
    # ---------------------------------------------------
    today = datetime.today()   
    yyyymm = today.strftime("%Y%m")        
    recommended_date = pd.to_datetime(today.strftime("%Y-%m-01"))  

    # ---------------------------------------------------
    # Step 2: Define exclusions & segments
    # ---------------------------------------------------
    extra_exclusions = [
        "EXPECTED_AMT_LESS_THAN_THRESHOLD",
        "FIRST_5_SNAPS",
        "INACTIVE_AS_OF_SNAP",
        "NO_REPAYMENT_TILL_SNAP"
    ]
    segments = ["GOVT", "IB", "TRADE"]

    # ---------------------------------------------------
    # Step 3: Generate dummy rows
    # ---------------------------------------------------
    new_rows = []
    for excl in extra_exclusions:
        for seg in segments:
            new_rows.append({
                "yyyymm": yyyymm,
                "exclusion": excl,
                "expected_amount": 0.0,      
                "actual_collection": 0.0,     
                "predicted_collection": 0.0,  
                "recommended_date": recommended_date, 
                "segment": seg
            })

    df_new = pd.DataFrame(new_rows)

    # ---------------------------------------------------
    # Step 4: Append
    # ---------------------------------------------------
    final_ex_df = pd.concat([extra_collected_exclusions_df, df_new], ignore_index=True)

    # Making sure dtypes are correct
    final_ex_df["expected_amount"] = final_ex_df["expected_amount"].astype(float)
    final_ex_df["actual_collection"] = final_ex_df["actual_collection"].astype(float)
    final_ex_df["predicted_collection"] = final_ex_df["predicted_collection"].astype(float)
    final_ex_df["recommended_date"] = pd.to_datetime(final_ex_df["recommended_date"], errors="coerce")

    return final_ex_df



def appending_data_to_db(db_connection,data,table_name):

    df = data.copy()
    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')

    df = data[data['recommended_date']==current_month_date]

    logging.info("Defining the table name")
    table = table_name

    logging.info("Ensuring column names in DataFrame match table columns or use an alias")
    columns = ', '.join(df.columns) 

    logging.info("Converting the data as list of tuples")
    rows_to_insert = [tuple(row) for row in df.values]

    logging.info("Creating INSERT statement with placeholders and number of %s should match the number of columns")
    placeholders = ', '.join(['%s'] * len(df.columns))

    logging.info("Insert Query")
    sql_insert_query = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"

    conn = db_connection
    if conn:
        cursor = conn.cursor()
        try:
            logging.info("Deleting existing data for the current month")
            sql_delete_query = f"DELETE FROM {table} WHERE recommended_date >= '{current_month_date}'"
            cursor.execute(sql_delete_query)
            
            logging.info(f"Successfully deleted {cursor.rowcount} rows from the '{table}' table.")

            logging.info("Executing the insert operation for all rows")
            cursor.executemany(sql_insert_query, rows_to_insert)
            
            logging.info("Commit the transaction to save changes")
            conn.commit()
            
            logging.info(f"Successfully inserted {cursor.rowcount} rows into the '{table}' table!")
            
        except (Exception, psycopg2.DatabaseError) as error:
            logging.info(f"Error during insertion: {error}")
            logging.info("Rolled back because of error occurs")
            conn.rollback()
            
        finally:
            logging.info("Close the cursor and connection")
            if cursor:
                cursor.close()
            if conn:
                conn.close()
                logging.info("Database connection closed.")
    else:
        logging.info("Could not perform insertion due to connection failure.")

    print("Data inserted successfully")



def updating_prev_month_actuals(db_connection, data, table_name):
    """
    Updates the previous month's actual_collection_adjusted and actual_collection
    values in the given DB table using values from the provided dataframe.
    
    Parameters:
        db_connection : psycopg2 connection object
        data : pandas DataFrame (must contain obligor_code, recommended_date, actual_collection_adjusted)
        table_name : str (target table in DB)
    """
    # Get current and previous month dates
    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')
    previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
    previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')

    # Filter for previous month data
    df = data[['segment','obligor_code', 'recommended_date', 'actual_collection_adjusted']]
    data_previous = df[df['recommended_date'] == previous_year_months]
    print("Previous month data to update:")
    print(data_previous)

    conn = db_connection
    if conn:
        cursor = conn.cursor()
        try:
            # Create temp table
            temp_table_name = "temp_collection_data"
            csv_buffer = StringIO()
            data_previous.to_csv(csv_buffer, index=False, header=False)
            csv_buffer.seek(0)

            create_temp_table_sql = f"""
            CREATE TEMP TABLE {temp_table_name} (
                segment TEXT,
                obligor_code VARCHAR(255),
                recommended_date DATE,
                actual_collection_adjusted NUMERIC(15, 2)
            ) ON COMMIT DROP;"""
            cursor.execute(create_temp_table_sql)

            # Copy data into temp table
            cursor.copy_from(csv_buffer, temp_table_name, sep=',')

            # ✅ Update both actual_collection_adjusted and actual_collection
            update_sql = f"""
            UPDATE {table_name} AS a
            SET 
                actual_collection_adjusted = t.actual_collection_adjusted,
                actual_collection = t.actual_collection_adjusted
            FROM {temp_table_name} AS t
            WHERE a.obligor_code = t.obligor_code
            AND a.recommended_date = t.recommended_date
            AND a.segment = t.segment;"""
            #AND (a.actual_collection_adjusted IS NULL OR a.actual_collection_adjusted = 0)
   
            cursor.execute(update_sql)
            conn.commit()
            print(f"Successfully updated {cursor.rowcount} rows in '{table_name}'.")

        except (Exception, psycopg2.DatabaseError) as error:
            print(f"Error during update: {error}")
            print("Rolled back because of error.")
            conn.rollback()
        finally:
            print("Closing cursor and connection...")
            if cursor:
                cursor.close()
            if conn:
                conn.close()
                print("Database connection closed.")
    else:
        print("Could not perform update due to connection failure.")


def updating_extra_collection_actual(db_connection,data,table_name):
 
    todays_date = pd.to_datetime('today')
    current_month_date = todays_date.to_period('M').to_timestamp().date().strftime('%Y-%m-%d')
    previous_year_months_offset = pd.to_datetime(current_month_date) - pd.DateOffset(months=1)
    previous_year_months = previous_year_months_offset.date().strftime('%Y-%m-%d')
 
    table = table_name
    df = data[['segment','recommended_date','exclusion','actual_collection']]
    df['recommended_date'] = pd.to_datetime(df['recommended_date'],format='mixed')
    data_previous = df[df['recommended_date']==previous_year_months]
    conn = db_connection
    if conn:
        cursor = conn.cursor()
        try:
            temp_table_name = "temp_collection_data"
            csv_buffer = StringIO()
            data_previous.to_csv(csv_buffer, index=False, header=False)
            csv_buffer.seek(0)
 
            create_temp_table_sql = f"""
            CREATE TEMP TABLE {temp_table_name} (
                segment VARCHAR(255),
                recommended_date DATE,
                exclusion VARCHAR(255),
                actual_collection NUMERIC(15, 2)
            ) ON COMMIT DROP;"""
            cursor.execute(create_temp_table_sql)
 
            cursor.copy_from(csv_buffer, temp_table_name, sep=',')
 
 
            update_sql = f"""
            UPDATE {table} AS a
            SET actual_collection = t.actual_collection
            FROM {temp_table_name} AS t
            WHERE a.segment = t.segment
            AND a.recommended_date = t.recommended_date
            AND a.exclusion = t.exclusion
            AND (a.actual_collection IS NULL OR a.actual_collection = 0);"""
            cursor.execute(update_sql)
            conn.commit()
            print(f"Successfully updated {cursor.rowcount} rows in '{table}'.")
 
        except (Exception, psycopg2.DatabaseError) as error:
            print(f"Error during insertion: {error}")
            print("Rolled back because of error occurs")
            conn.rollback()
        finally:
            print("Close the cursor and connection")
            if cursor:
                cursor.close()
            if conn:
                conn.close()
                print("Database connection closed.")
    else:
        print("Could not perform insertion due to connection failure.")