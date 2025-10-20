import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
from data_pipeline.log import get_logger
from data_pipeline.db_client import SQLClient
import logging
import pandas as pd
import time
import yaml
import json
from collections import OrderedDict
from typing import List
from datetime import datetime
from newspaper import Article, api
import pytz
from data_pipeline.utils import tz_convert

logger = get_logger(level=logging.INFO)

try:
    db_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'finnhub')
except:
    db_client = None

def fetch_sec_report(symbols: List[str], dt_from: str = None, dt_to: str = None):
    """
    Fetech news articles for symbols
    dt_from, dt_to: US/Eastern. Convert to UTC time because DB created_at is UTC. DBveaver show local 
    """
    if isinstance(symbols, list) and len(symbols) > 1:
        symbols = tuple(symbols)
    else:
        symbols = f"('{symbols[0]}')"
    
    if dt_from is None:
        dt_from = "0001-01-01"
    if dt_to is None:
        dt_to = datetime.now().strftime("%Y-%m-%d")

    tb_name = "company_sec_filing_form_summary"
    sql_str = f"""SELECT * FROM {tb_name}
    WHERE ticker in {symbols} 
    AND filing_date >= '{dt_from}' 
    AND filing_date <= '{dt_to}'
    AND form in ('10-K', '10-Q')
    ;
    """

    strat_df = db_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df.rename(columns = {"ticker": "symbol"}, inplace = True)
    strat_df['filing_date'] = strat_df['filing_date'].apply(pd.to_datetime).apply(lambda x:x.tz_localize("US/Eastern"))
    strat_df.sort_values(by = ["filing_date"], inplace=True)
    strat_df.set_index(["filing_date"], inplace=True) #filing_date US

    return strat_df

def fetch_news_finnhubdb(symbols: List[str], dt_from: str = None, dt_to: str = None):
    """
    Fetech news LLM summary from Finnhub
    dt_from, dt_to: 
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    if isinstance(symbols, list) and len(symbols) > 1:
        symbols = tuple(symbols)
    else:
        symbols = f"('{symbols[0]}')"
    
    if dt_from is None:
        dt_from = "1900-01-01"
    if dt_to is None:
        dt_to = datetime.now().strftime("%Y-%m-%d")
    dt_from = list(map(lambda x: int(x), dt_from.split("-")))
    dt_from = pd.Timestamp(year = dt_from[0], month=dt_from[1], day=dt_from[2], hour=0, minute=0, second=0)
    dt_to = list(map(lambda x: int(x), dt_to.split("-")))
    dt_to = pd.Timestamp(year = dt_to[0], month=dt_to[1], day=dt_to[2], hour=23, minute=59, second=59)

    tb_name = "coy_news"
    sql_str = f"""SELECT news_ts AS Date, symbol, sentiment, llm_summary, url FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, news_ts ORDER BY updated_ts_utc DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol in {symbols}
        AND news_ts >= '{dt_from}' 
        AND news_ts <= '{dt_to}'
    ) A
    WHERE  rnk = 1
    """
    strat_df = db_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1]).dropna()
    # strat_df['filing_date'] = strat_df['filing_date'].apply(pd.to_datetime).apply(lambda x:x.tz_localize("US/Eastern"))
    strat_df["llm_summary"] = strat_df[['sentiment', "llm_summary"]].apply(lambda x: f"Sentiment: {x.sentiment}\nAnalysis: \n{x.llm_summary}", axis = 1)
    strat_df.rename(columns={"date": "Date", "llm_summary": "summary"}, inplace = True)
    strat_df.sort_values(by = ["Date"], inplace=True)
    strat_df.set_index(["Date"], inplace=True) #filing_date US
    strat_df = strat_df[["symbol", "summary", "url"]]

    return strat_df

if __name__ == "__main__":
    import pickle
    dt1 = '2024-01-01'
    dt2 = '2024-08-17'
    symbols = ["A", "AAPL", "TSLA", "NVDA", "MSFT", "A", "BABA"]
    df_sec = fetch_sec_report(symbols)#, dt1, dt2)
    df_new = fetch_news_finnhubdb(symbols, dt1, dt2)
    with open("./df_newsec.pkl", "wb") as fp:
        pickle.dump([df_new, df_sec], fp)
    # out.to_csv("/Users/shenggao/work/PilotAI-LLM/stock_pick/strat_with_perp3.csv", sep="\t")
