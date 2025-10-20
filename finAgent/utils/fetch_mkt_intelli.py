import os
import sys
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent.parent))

from data_pipeline.db_client import SQLClient
from finAgent.market_intelligent.price_mi import fetch_mi_price
import pandas as pd
import json

def fetch_price_intelli(symbol, tb_name = "mkt_intelli_price"):
    def get_direction(x):
        act = json.loads(x)
        if act["action"] == "BUY":
            return 1
        elif act["action"] == "HOLD":
            return 0
        else:
            return -1
        
    client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
    mi_df = fetch_mi_price(symbol, client = client)

    price_df = pd.DataFrame()
    price_df = price_df.ta.ticker(symbol)
    def mm(x):
        return x.date().strftime("%Y-%m-%d")
    price_df['dt'] = price_df.index.map(mm)
    price_df.reset_index(inplace = True)        
    price_df = price_df[["Date", "Close", "dt"]].set_index("dt")

    data = price_df.join(mi_df, how = "inner")
    data = data.reset_index()[["Date", "Close", "json"]]

    data["direction"] = data["json"].apply(get_direction)

    return data

if __name__ == "__main__":
    fetch_price_intelli("TSLA")

