import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
from sensor.log import get_logger
from sensor.db_client import SQLClient
from sensor.utils import tz_convert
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
news_benzinga_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'benzinga')


def fetch_news_benzinga(symbols: List[str], dt_from: datetime, dt_to: datetime):
    """
    Fetech news articles for symbols
    dt_from, dt_to: US/Eastern. Convert to UTC time because DB created_at is UTC. DBveaver show local 
    """
    if isinstance(symbols, list) and len(symbols) > 1:
        symbols = tuple(symbols)
    else:
        symbols = f"('{symbols[0]}')"
    dt_from = tz_convert(dt_from, 'US/Eastern', 'UTC')
    dt_to = tz_convert(dt_to, 'US/Eastern', 'UTC')
    tb_name = "bz_news"
    sql_str = f"""SELECT * FROM {tb_name}
    WHERE symbol in {symbols} 
    AND created_at >='{dt_from}' 
    AND created_at <= '{dt_to}'
    ;
    """

    strat_df = news_benzinga_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    def clean_text(x):
        try:
            raw_text = json.loads(x)['body']
            text = api.fulltext(raw_text)
        except:
            text = ""
        return text
                          
    strat_df['text_clean'] = strat_df['data'].apply(clean_text)
    # strat_df['created_at_east'] = strat_df['created_at'].apply(lambda x: tz_convert(x, "UTC", 'US/Eastern'))
    strat_df['created_at_east'] = strat_df['created_at'].apply(lambda x: pd.to_datetime(x).tz_convert("US/Eastern"))# lambda x: tz_convert(x, "UTC", 'US/Eastern'))
    strat_df.sort_values(by = ["created_at_east"], inplace=True)
    #drop duplicated news, url different but context same
    strat_df.drop_duplicates(subset=['text_clean'], inplace=True)

    #index datetime name = Date
    strat_df.rename(columns = {"created_at_east": "Date"}, inplace = True)
    strat_df.set_index(["symbol", "Date"], inplace=True)

    return strat_df

if __name__ == "__main__":
    dt1 = datetime(2024, 7, 16, 0, 0, 0)
    dt2 = datetime(2024, 7, 21, 8, 59, 59)
    fetch_news_benzinga(["AAPL", "GOOG"], dt1, dt2)
    # out.to_csv("/Users/shenggao/work/PilotAI-LLM/stock_pick/strat_with_perp3.csv", sep="\t")
