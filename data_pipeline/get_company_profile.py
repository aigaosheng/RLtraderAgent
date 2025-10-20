import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
from data_pipeline.log import get_logger
from data_pipeline.db_client import SQLClient
import logging
import pandas as pd

logger = get_logger(level=logging.INFO)

try:
    db_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'finnhub')
except:
    db_client = None

def fetch_company_profile(symbols):
    """
    Fetech news articles for symbols
    dt_from, dt_to: US/Eastern. Convert to UTC time because DB created_at is UTC. DBveaver show local 
    """
    if isinstance(symbols, str):
        symbols = [symbols]

    if isinstance(symbols, list) and len(symbols) > 1:
        symbols = tuple(symbols)
    else:
        symbols = f"('{symbols[0]}')"
    
    tb_name = "company_profile"
    sql_str = f"""SELECT * FROM {tb_name}
    WHERE ticker in {symbols} ;
    """
    sql_str = f"""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY ticker ORDER BY updated_date_utc DESC ) AS rnk
        FROM {tb_name}
        WHERE ticker in {symbols}
    ) A
    WHERE  rnk = 1
    """

    strat_df = db_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df.rename(columns = {"ticker": "symbol"}, inplace = True)
    strat_df.set_index("symbol", inplace = True) #name, gsector, gind, gsubind, description
    return strat_df[["name", "description", "gsector", "gsubind"]]

if __name__ == "__main__":
    fetch_company_profile(["AAPL"])#, dt1, dt2)
    # out.to_csv("/Users/shenggao/work/PilotAI-LLM/stock_pick/strat_with_perp3.csv", sep="\t")
