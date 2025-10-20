from pathlib import Path
import sys
import os
project_pth = str(Path(os.path.abspath(__file__)).parent.parent)
if project_pth not in sys.path:
    sys.path.append(project_pth)
import finnhub
import pandas as pd
from datetime import datetime, timezone
from typing import Union
import pytz

finnhub_client = finnhub.Client(api_key=os.getenv("FINNHUB_API_KEY"))

def dt_utc_converter(dt: Union[datetime,int]) -> Union[datetime, int]:
    if isinstance(dt, datetime):
        utc_v = int(dt.replace(tzinfo=timezone.utc).timestamp())
    else:
        utc_v = datetime.utcfromtimestamp(dt)
    return utc_v

def price_fetch(symbol, timeframe = "D", dt_from: datetime = datetime.now(), dt_to: datetime = datetime.now()):    
    price_hist = finnhub_client.stock_candles(symbol, timeframe, dt_utc_converter(dt_from), dt_utc_converter(dt_to))
    price_hist.pop("s")

    price_df = pd.DataFrame(price_hist) 
    price_df.rename(columns = {"c":"Close", "h": "High", "l": "Low", "o": "Open", "v": "Volume", "t": "Date"}, inplace = True)
    price_df["Date"] = price_df["Date"].apply(dt_utc_converter)
    price_df.set_index("Date", inplace = True)

    return price_df