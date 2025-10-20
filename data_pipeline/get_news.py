import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
from data_pipeline.log import get_logger
from data_pipeline.db_client import SQLClient
from data_pipeline.utils import tz_convert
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

logger = get_logger(level=logging.INFO)


def fetch_news_benzinga(symbols: List[str], dt_from: datetime = None, dt_to: datetime = None):
    """
    Fetech news articles for symbols
    dt_from, dt_to: US/Eastern. Convert to UTC time because DB created_at is UTC. DBveaver show local 
    """
    if isinstance(symbols, list) and len(symbols) > 1:
        symbols = tuple(symbols)
    else:
        symbols = f"('{symbols[0]}')"
    if not dt_from:
        dt_from = datetime(1900, 1, 1, 0, 0, 0)
    dt_from = tz_convert(dt_from, 'US/Eastern', 'UTC')

    if not dt_to:
        dt_to = datetime.now()

    dt_to = tz_convert(dt_to, 'US/Eastern', 'UTC')
    tb_name = "bz_news"
    sql_str = f"""SELECT * FROM {tb_name}
    WHERE symbol in {symbols} 
    AND created_at >='{dt_from}' 
    AND created_at <= '{dt_to}'
    ;
    """

    news_benzinga_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'benzinga')
    strat_df = news_benzinga_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    def clean_text(x):
        try:
            raw_text = json.loads(x)['body']
            text = api.fulltext(raw_text)
        except:
            text = raw_text
        return text
                          
    strat_df['text_clean'] = strat_df['data'].apply(clean_text)
    # strat_df['created_at_east'] = strat_df['created_at'].apply(lambda x: tz_convert(x, "UTC", 'US/Eastern'))
    strat_df['created_at_east'] = strat_df['created_at'].apply(lambda x: pd.to_datetime(x).tz_convert("US/Eastern"))# lambda x: tz_convert(x, "UTC", 'US/Eastern'))
    strat_df.sort_values(by = ["created_at_east"], inplace=True)
    #drop duplicated news, url different but context same
    strat_df.drop_duplicates(subset=['text_clean'], inplace=True)

    #index datetime name = Date
    strat_df.rename(columns = {"created_at_east": "Date_east"}, inplace = True)
    strat_df.rename(columns = {"created_at": "Date_utc"}, inplace = True)
    # strat_df.set_index(["symbol", "Date"], inplace=True)
    strat_df = strat_df[["Date_east", "Date_utc", "symbol", "text_clean", "url"]]

    return strat_df

if __name__ == "__main__":
    import pickle
    dt1 = datetime(2024, 1, 1, 0, 0, 0)
    dt2 = datetime(2024, 8, 17, 23, 59, 59)
    symbols = ["A", "AAPL", "TSLA", "NVDA", "MSFT", "A", "BABA"]
    df = fetch_news_benzinga(symbols, dt1, dt2)
    with open("./df_news_raw.pkl", "wb") as fp:
        pickle.dump([df, symbols], fp)
    # out.to_csv("/Users/shenggao/work/PilotAI-LLM/stock_pick/strat_with_perp3.csv", sep="\t")
