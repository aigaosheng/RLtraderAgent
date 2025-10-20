import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
from sensor.log import get_logger
from sensor.db_client import SQLClient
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
from sensor.utils import tz_convert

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
        dt_now = datetime.now().strftime("%Y-%m-%d")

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
    strat_df.set_index(["form", "symbol", "filing_date"], inplace=True)

    return strat_df

if __name__ == "__main__":
    dt1 = '2023-01-01'
    dt2 = '2024-07-22'
    fetch_sec_report(["AAPL", "GOOG"], dt1, dt2)
    # out.to_csv("/Users/shenggao/work/PilotAI-LLM/stock_pick/strat_with_perp3.csv", sep="\t")
