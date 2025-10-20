import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta
import io
import json
import vectorbt as vbt
import pytz
# from data_pipeline.finnhub_load import price_fetch 

import pickle
import os
from pathlib import Path
from data_pipeline.db_client import SQLClient

try:
    client = SQLClient('postgres', 'postgres', "localhost", "5432", "postgres")
except:
    client = None

try:
    finnhub_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'finnhub')
except:
    finnhub_client = None

def fetech_signal_llm_ta_fusion(symbol, tb_name = "ta_signal_llm_fusion", model_name = "gpt-4o-mini", input_source = "ta"):
    """
    tb_name: DB table name for LLM fusing TA/Text signal
    Note: datetime MUST be US/Eastern
    """
    if model_name:
        model_cond = f"AND model_name = '{model_name}'"
    else:
        model_cond = ""
    if input_source:
        input_source_cond = f"AND input_src = '{input_source}'"
    else:
        input_source_cond = ""

    sql_str = f"""SELECT * FROM (
        SELECT dt, signal as action, ROW_NUMBER() OVER(PARTITION BY dt ORDER BY created_at DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol = '{symbol}'
        {model_cond}
        {input_source_cond}
    ) A
    WHERE  rnk = 1    
    """
    strat_df = client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df['dt'] = strat_df['dt'].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(datetime.strftime(x, "%Y-%m-%d"),"%Y-%m-%d"))).drop(columns = ["rnk"])
    # strat_df['dt'] = strat_df['dt'].apply(lambda x: datetime.strptime(x.strftime("%Y-%m-%d"), "%Y-%m-%d"))
    strat_df.set_index('dt', inplace=True)
    if not strat_df.index.is_monotonic_increasing:
        strat_df.sort_index(inplace = True)

    def act_fc(x):
        if x:
            if "buy" in x.lower():
                return "buy"
            if "sell" in x.lower():
                return "sell"
            return "hold"
        else:
            return "hold"
    strat_df["action"] = strat_df["action"].apply(lambda x: act_fc(x))
    
    return strat_df

def fetech_llm_signal_v2_staging(symbol, tb_name = "technical_analysis_v2"):
    """
    tb_name: DB table name for LLM fusing TA/Text signal
    Note: datetime MUST be US/Eastern
    """
    sql_str = f"""SELECT * FROM (
        SELECT symbol, model_input_date AS dt, signal as action, 
        ROW_NUMBER() OVER(PARTITION BY model_input_date ORDER BY created_at DESC ) AS rnk       
        FROM {tb_name}
        WHERE symbol = '{symbol}'
    ) A 
    WHERE rnk=1
    """
    strat_df = finnhub_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df['dt'] = strat_df['dt'].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(datetime.strftime(x, "%Y-%m-%d"),"%Y-%m-%d"))).drop(columns = ["rnk"])
    # strat_df['dt'] = strat_df['dt'].apply(lambda x: datetime.strptime(x.strftime("%Y-%m-%d"), "%Y-%m-%d"))

    strat_df.set_index('dt', inplace=True)
    if not strat_df.index.is_monotonic_increasing:
        strat_df.sort_index(inplace = True)
    
    def act_fc(x):
        if x:
            if "buy" in x.lower():
                return "buy"
            if "sell" in x.lower():
                return "sell"
            return "hold"
        else:
            return "hold"
    strat_df["action"] = strat_df["action"].apply(lambda x: act_fc(x))

    return strat_df    

def fetech_llm_signal_v2_stock_pool_staging(tb_name = "technical_analysis_v2"):
    """
    tb_name: DB table name for LLM fusing TA/Text signal
    Note: datetime MUST be US/Eastern
    """
    sql_str = f"""SELECT DISTINCT symbol FROM {tb_name};
    """
    strat_df = finnhub_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df = list(strat_df.symbol)

    sql_str = f"""SELECT DISTINCT symbol FROM technical_analysis;
    """
    strat_df2 = finnhub_client.query_adhoc(sql_str, column_headers = True)
    strat_df2 = pd.DataFrame(strat_df2[0], columns = strat_df2[1])
    strat_df2 = list(strat_df2.symbol)

    strat_df = list(set(strat_df).intersection(set(strat_df2)))

    return strat_df 

def fetech_signal_llm_multimodal(symbol, tb_name = "technical_analysis"):
    """
    tb_name: DB table name for LLM fusing TA/Text signal
    Note: datetime MUST be US/Eastern
    """
    sql_str = f"""SELECT * FROM (
        SELECT symbol, created_at AS dt, signal as action, 
        ROW_NUMBER() OVER(PARTITION BY to_char(created_at, 'yyyy-mm-dd') ORDER BY created_at DESC ) AS rnk       
        FROM {tb_name}
        WHERE symbol = '{symbol}'
    ) A 
    WHERE rnk=1
    """
    strat_df = finnhub_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df['dt'] = strat_df['dt'].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(datetime.strftime(x, "%Y-%m-%d"),"%Y-%m-%d"))).drop(columns = ["rnk"])
    # strat_df['dt'] = strat_df['dt'].apply(lambda x: datetime.strptime(x.strftime("%Y-%m-%d"), "%Y-%m-%d"))
    strat_df.set_index('dt', inplace=True)
    if not strat_df.index.is_monotonic_increasing:
        strat_df.sort_index(inplace = True)

    def act_fc(x):
        if x:
            if "buy" in x.lower():
                return "buy"
            if "sell" in x.lower():
                return "sell"
            return "hold"
        else:
            return "hold"
    strat_df["action"] = strat_df["action"].apply(lambda x: act_fc(x))

    return strat_df    
# fetech_signal_llm_ta_fusion("TSLA")
# fetech_signal_llm_multimodal("TSLA")
# fetech_llm_signal_v2_stock_pool_staging()
# fetech_llm_signal_v2_staging("A")