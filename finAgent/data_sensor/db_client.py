from psycopg2 import pool, OperationalError, InterfaceError
import logging
import os
import time
import pytz
from datetime import datetime
from tqdm import tqdm
import pandas as pd

import logging

logger = logging.getLogger(__name__)

class SQLClient:
    def __init__(self, username, password, host, port, database):
        self.username = username
        self.password = password
        self.host = host
        self.port = port
        self.database = database
        self._init_conn()

    def _init_conn(self, restart=False):
        if restart:
            self.connection_pool.closeall()
        self.connection_pool = pool.SimpleConnectionPool(1, 10, 
                                                         user=self.username,
                                                         password=self.password,
                                                         host=self.host,
                                                         port=self.port,
                                                         database=self.database,
                                                         connect_timeout=10)
    
    def _get_valid_connection(self, attempt_reinit=True):
        max_attempts = 3
        # If conn is valid, then use conn. Else, get another from pool
        for attempt in range(max_attempts):
            conn = self.connection_pool.getconn()
            if not self._is_connection_valid(conn):
                self.connection_pool.putconn(conn, close=True)
                continue
            return conn
        
        # At this stage, no valid conn in pool. Re-init entire pool
        if attempt_reinit:
            logging.info("Re-init pool due to repeated invalid connections")
            self._reinit_pool()
            return self._get_valid_connection(attempt_reinit=False) # prevent infinite init
        else:
            raise Exception("Failed to obtain a valid connection after re-initializing the pool.")
    
    def _is_connection_valid(self, conn):
        # Check if connection is valid
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            return True
        except (OperationalError, InterfaceError):
            return False

    def query_adhoc(self, query, params=None, column_headers=False):
        # Acquire a valid connection
        start = time.time()
        conn = self._get_valid_connection()
        logging.info(f"Get conn time: {round(time.time() - start, 4)}s")
        try:
            with conn.cursor() as cur:
                cur.execute(query, params)
                if query.strip().upper().startswith('SELECT'):
                    results = cur.fetchall()
                    if column_headers:
                        headers = [desc[0] for desc in cur.description]
                        return results, headers 
                    else:
                        return results
                else:
                    conn.commit()
        except Exception as e:
            logging.info(f"Failed to execute query due to: {e}")
            return None
        finally:
            self.connection_pool.putconn(conn)
            logging.info(f"SQL time: {round(time.time() - start, 4)}s")

    def update_adhoc(self, query, params=None):
        start = time.time()
        conn = self._get_valid_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(query, params)
                conn.commit() 
        except Exception as e:
            conn.rollback()
            print(f"Failed to execute update due to: {e}")
        finally:
            self.connection_pool.putconn(conn) 
            logging.info(f"SQL time: {round(time.time() - start, 4)}s")

    def close_all_connections(self):
        self.connection_pool.closeall()

    def query_news(self, ticker, from_date, to_date):
        sql = '''SELECT distinct headline, related, source, 
                 llm_summary,
                 url, created_ts_utc, sentiment, confidence
                 FROM coy_news_sentiment
                 WHERE related = %(ticker)s AND
                 DATE(created_ts_utc) >= %(from_date)s AND
                 DATE(created_ts_utc) <= %(to_date)s
                 ORDER BY created_ts_utc DESC
                 '''
        params = {"ticker": ticker, "zack": "%zacks%", "from_date": from_date, "to_date": to_date}
        return self.query_adhoc(sql, params)

    def update_db(self, df, tb_name):
        #write dataFrame into DB
        df["created_at"] = pytz.timezone("UTC").localize(datetime.now())

        i_values = df.to_records(index = False).tolist()
        cols_order = list(df.columns)
        cols_str = ", ".join(cols_order)
        fmt_str = ", ".join(["%s"] * len(cols_order))
        sql_str = f"""
            INSERT INTO {tb_name} ({cols_str})
            VALUES ({fmt_str})
            """
        for v in tqdm(i_values):
            self.update_adhoc(sql_str, v)

    def create_table(self, df, tb_name):
        def type_convert_sql(tname):
            if isinstance(tname, str):
                return "text"
            elif isinstance(tname, pd.Timestamp):
                return "timestamptz"
            elif isinstance(tname, float):
                return "float8"
            elif isinstance(tname, dict):
                return "jsonb"
            elif isinstance(tname, int):
                return "int8"
            else:
                return "text"

        #DataFrame as table schema        
        df["created_at"] = pytz.timezone("UTC").localize(datetime.now())
        cols_order = list(df.columns)
        data_type = []
        for col in cols_order:
            data_type.append(f"{col} {type_convert_sql(df.loc[0][col])} NULL")
        data_type = ",\n".join(data_type)
        sql_str = f"""
        CREATE TABLE IF NOT EXISTS {tb_name} (
            {data_type}
        );
        """
        self.update_adhoc(sql_str, None)