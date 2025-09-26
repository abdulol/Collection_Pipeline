import os
import numpy as np
import pandas as pd

import psycopg2
from dotenv import load_dotenv

def connecting_to_database():
    """
    Connects to the production database using credentials from a .env file.
    """
    # Load environment variables from the .env file
    load_dotenv()

    # Get the credentials from the environment variables
    db_host = os.getenv("DB_HOST")
    db_user = os.getenv("DB_USER")
    db_pass = os.getenv("DB_PASS")
    db_name = os.getenv("DB_NAME")
    db_port = os.getenv("DB_PORT")

    try:
        # Establish the connection
        conn = psycopg2.connect(
                            database=db_name,
                            user=db_user,
                            password=db_pass,
                            host=db_host,
                            port=db_port)
        print("Successfully connected to the production database!")
        return conn

    except Exception as e:
        print(f"Error connecting to the production database: {e}")
        return None



def reading_data(conn):

    todays_date = pd.to_datetime('today')
    current_year_month_for_file = todays_date.to_period('M').to_timestamp().date().strftime('_%Y_%m')

    sql_query_full_data = "SELECT * FROM accounting_items"
    full_data_df = pd.read_sql_query(sql_query_full_data, conn)
    full_data_df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Raw_Data/full_data'+current_year_month_for_file+'.csv',index=False)

    sql_query_invoice = "SELECT * FROM accounting_items WHERE doc_type = 'INVOICE'"
    invoice_df = pd.read_sql_query(sql_query_invoice, conn)
    invoice_df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Raw_Data/invoice'+current_year_month_for_file+'.csv',index=False)

    sql_query_collection = "SELECT * FROM accounting_items WHERE doc_type = 'COLLECTION'"
    collection_df = pd.read_sql_query(sql_query_collection, conn)
    collection_df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Raw_Data/collection'+current_year_month_for_file+'.csv',index=False)

    sql_query_adjustment = "SELECT * FROM accounting_items WHERE doc_type = 'MISC'"
    adjustment_df = pd.read_sql_query(sql_query_adjustment, conn)
    adjustment_df.to_csv('s3://twodotseven/automated-pipelines/collections-pipeline/test/Raw_Data/adjustment'+current_year_month_for_file+'.csv',index=False)

    return full_data_df,invoice_df,collection_df,adjustment_df