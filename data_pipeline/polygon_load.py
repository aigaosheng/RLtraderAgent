from pathlib import Path
import sys
import os
project_pth = str(Path(os.path.abspath(__file__)).parent.parent)
if project_pth not in sys.path:
    sys.path.append(project_pth)

import pandas as pd
from datetime import datetime
import requests
import logging
from time import sleep

logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level = logging.INFO)
logger = logging.getLogger(__name__)


def price_fetch(symbol, timeframe = "D", dt_from: datetime = datetime.now(), dt_to: datetime = datetime.now(), is_adjusted = False):
    api_key = os.getenv("POLYGON_API_KEY")
    start = dt_from.strftime("%Y-%m-%d")
    end = dt_to.strftime("%Y-%m-%d")

    adjusted = "true" if is_adjusted else "false"

    url_polygon = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{start}/{end}?adjusted={adjusted}&apiKey={api_key}"
    retries = 3

    price_df = None
    session = requests.Session()
    for _ in range(retries):
        with session.get(url_polygon) as response:
            data = response.json()
            if data is not None and data.get('queryCount', 0) > 0:
                price_df = pd.DataFrame(data['results']) 
                price_df.rename(columns = {"c":"Close", "h": "High", "l": "Low", "o": "Open", "v": "Volume", "t": "Date"}, inplace = True)
                price_df["Date"] = price_df["Date"].apply(lambda x: pd.to_datetime(x, unit='ms'))
                price_df.set_index("Date", inplace = True)
                price_df = price_df[["Open", "High", "Low", "Close", "Volume"]]
                logger.info(f"** Fetch price OK from Polygon: {symbol} ")
                break
            sleep(2.0)
    if price_df is None:
        logger.warning(f"** Fetch price fail from Polygon: {symbol}")
        raise Exception(f"** Warning: fetch price data fail from Polygon")
    
    return price_df

if __name__ == "__main__":
    symbol = "AAPL"
    dt_from = datetime.strptime("1980-09-10", "%Y-%m-%d")
    dt_to = datetime.strptime("1980-09-20", "%Y-%m-%d")
    d1 = price_fetch(symbol, dt_from = dt_from, dt_to = dt_to, is_adjusted=True)
    d2 = price_fetch(symbol, dt_from = dt_from, dt_to = dt_to, is_adjusted=False)
    d1