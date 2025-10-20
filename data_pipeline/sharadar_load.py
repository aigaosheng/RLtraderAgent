import os
import boto3
import pendulum
import time 
import zipfile
from datetime import datetime, timedelta
import io
import pandas as pd
import logging
from functools import cached_property, lru_cache
from pathlib import Path
import shutil
import pytz
import json
import sys
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))

from data_pipeline.config_cache import *

logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level = logging.INFO)
logger = logging.getLogger(__name__)

AWS_ACCESS_KEY_ID=""
AWS_SECRET_ACCESS_KEY=""
AWS_BUCKET=""

@lru_cache(maxsize = 2)
def init_s3():
    st1 = time.time()
    # Initialize S3 client (leave credentials out when running on EC2 with proper IAM role)
    access_key_id = os.getenv("AWS_ACCESS_KEY_ID_PRICE", AWS_ACCESS_KEY_ID)
    secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY_PRICE", AWS_SECRET_ACCESS_KEY)
    bucket = os.getenv("AWS_BUCKET_PRICE", AWS_BUCKET)
    if not access_key_id or not secret_access_key or not bucket:
        raise Exception(f"** Set AWS access key and ID in env, AWS_ACCESS_KEY_ID_PRICE, AWS_SECRET_ACCESS_KEY_PRICE, AWS_BUCKET_PRICE")
    
    s3 = boto3.client(
        "s3", 
        aws_access_key_id = access_key_id,
        aws_secret_access_key = secret_access_key
    )
    contents = [meta.get("Key") for meta in s3.list_objects(Bucket = bucket).get("Contents")] 
    logger.info(f"** time on init_s3 -> {time.time() - st1}")
    return s3, bucket, contents

@lru_cache(maxsize = 16)
def download_ohlcv(cache_tag, keep_history_days):
    """
    current_dt: any str, which only function as a trig signal. If value is not cached, then redownload. Normally use current date. So first request in a new day trig.
    refresh_local: bool. True: delete local folder if exists (i.e. download from AWS and update data). False: for local debug to reduce download time. Default: True (production)

    because price daily update, only cache 1-day latest. 

    return latest sharadar data date, e.g. 20241106
    """
    # Connect AWS
    try:
        s3, bucket, contents = init_s3()
    except Exception as e:
        raise Exception(f"** S2 connection fail on init_s3 -> {e}")

    max_retries = 2
    prefix_cache = "sharadar"
    #
    st1 = time.time()
    # contents = [meta.get("Key") for meta in s3.list_objects(Bucket = bucket).get("Contents")] 
    logger.info(f"** time on connect AWS -> {time.time() - st1}")
    logger.info(f"** # of contents -> {len(contents)}, e.g. {contents[0]}")
    folders = {path.split("/") [0] for path in contents if "/" in path}
    logger.info(f"** folders -> {folders}")
    latest = max(name for name in folders if name.isdigit() and len(name) == 8)
    logger.info(f"** sharadar latest date -> {latest}")

    #check the latest dt is ready in local
    find_cache_file = check_cache_file(latest, "sharadar", compression="", memory_map=True, is_pickle=True)
    if find_cache_file:
        cache_data = load_data_local(latest, prefix="sharadar", compression = "", memory_map=True, is_pickle = USE_PICKLE)
        if not isinstance(cache_data, bool):
            return cache_data
    
    flt_cont = list(filter(lambda x: x.startswith(latest + "/") and x.endswith(".zip") and ("SHARADAR_SEP_2" in x or "SHARADAR_SFP_2" in x), contents))
    contents = sorted(flt_cont)
    #
    cur_pth = DATA_CACHE_ROOT/f"{latest}"
    cur_pth.mkdir(exist_ok = True)
    #
    for _ in range(max_retries):
        # Fetch S3 objects                                    
        try:
            # Download files
            df_stack = []
            for source in contents:
                dest = cur_pth/source.split("/")[-1]
                st1 = time.time()
                if not dest.exists():
                    s3.download_file(bucket, source, dest)
                    logger.info(f"** time on download_file -> {source} -> {dest} -> {time.time() - st1}")
                else:
                    logger.info(f"** download_file already done")

                st1 = time.time()
                cols = ['open', 'high','low','close','volume','closeadj']
                dftmp = pd.read_csv(dest, compression = "zip", header = 0, sep=',', quotechar='"', usecols = ['ticker', 'date'] + cols, memory_map = True)

                if keep_history_days:
                    first_day = (datetime.strptime(dftmp['date'].max(), "%Y-%m-%d") - timedelta(days = keep_history_days)).strftime("%Y-%m-%d")
                    msk = dftmp["date"] >= first_day
                    dftmp = dftmp[msk]

                # dftmp['date'] = dftmp['date'].astype("category")
                # dftmp['ticker'] = dftmp['ticker'].astype("category")
                # for v in cols:
                #     dftmp[v] = dftmp[v].astype("float32")

                logger.info(f"** time on read_csv -> {time.time() - st1}")
                df_stack.append(dftmp)
            # s3.close()            
            #
            cached_ohlcv = pd.concat(df_stack)
            # if keep_history_days:
            #     first_day = (datetime.strptime(cached_ohlcv['date'].max(), "%Y-%m-%d") - timedelta(days = keep_history_days)).strftime("%Y-%m-%d")
            #     msk = cached_ohlcv["date"] >= first_day
            #     cached_ohlcv = cached_ohlcv[msk]

            cols = ["open",	"high",	"low", "close", "volume", "closeadj"]
            cached_ohlcv = cached_ohlcv.dropna().set_index(["date", "ticker"]).sort_index()[cols]
            valid_tickers = set(cached_ohlcv.index.get_level_values(1).unique())
            save_data_local([latest, cached_ohlcv, valid_tickers], latest, prefix_cache, compression = "", is_pickle = USE_PICKLE)

            # self.cached_latest_dt = latest
            logger.info("** cache ready")
            # del cached_ohlcv
            del dftmp
            del df_stack
            data_price = latest, cached_ohlcv, valid_tickers
            return data_price
        except Exception as e:
            logger.info(f"** S3 download fail -> {e}")
            time.sleep(2.0)
    # s3.close()
    return None
        
@lru_cache(maxsize=1)
def cache_read_csv(dest):
    dftmp = pd.read_csv(dest, compression = "zip", header = 0, sep=',', quotechar='"', memory_map = True)
    return dftmp

def read_cache(symbols: str, dt_from: str = "2024-10-01", dt_to: str = "2024-10-10", dt_now: str = datetime.now().strftime("%Y%m%d")):
    """
    symbols: comma seperated ticker list, e.g. "AAPL,QQQ". if tickers not in cached data, will remove. All return if symbols is None or empty
    dt_from: first date of price
    dt_to: last date of price
    dt_now: ONLY as a cache refresh trig signal. If dt_now changed, will trig download remote data and refresh cache
    refresh_local: True - re-download from AWS to local even local data exists. False: use local if exist. Default: True

    return: pandas, multiple index: date, ticker. columns: open, high, low, close, volume,closeadj
    """
    try:
        st1 = time.time()
        #download to local, dt_now >= latest_dt.
        cache_data = download_ohlcv(dt_now, MAX_HIST_DAYS)
        logger.info(f"** time on download_ohlcv -> {time.time() - st1}")
        if cache_data is not None:
            latest_dt_aws, cached_ohlcv, valid_tickers = cache_data
        
        #local file
        prefix_cache = "sharadar"
        st1 = time.time()
        # cached_ohlcv, valid_tickers = load_data_local(latest_dt, prefix_cache, compression="", memory_map = True, is_pickle = USE_PICKLE)
        if not USE_PICKLE:
            cached_ohlcv.set_index(["date", "ticker"], inplace = True)
            if not cached_ohlcv.index.is_monotonic_increasing:
                cached_ohlcv = cached_ohlcv.sort_index()
        logger.info(f"** time on load_data_local -> {time.time() - st1}")
        if not USE_PICKLE:
            st1 = time.time()
            valid_tickers = set(cached_ohlcv.index.get_level_values(1).unique())
            logger.info(f"** time on valid_tickers -> {time.time() - st1}")        

        # Ticker filter
        if not symbols:
            idx = pd.IndexSlice
            df_price = cached_ohlcv.loc[idx[dt_from:dt_to, :], :]                
        else:                
            tickers = tuple(filter(lambda x: x in valid_tickers, map(lambda x: x.strip().upper(), symbols.split(","))))
            if not tickers: 
                logger.warning(f"** ALL tickers are invalid. Return None")
                return None
            logger.info(f"** valid tickers -> {tickers}")
            idx = pd.IndexSlice
            df_price = cached_ohlcv.loc[idx[dt_from:dt_to, symbols], :]                
    except Exception as e:
        logger.warning(f"** Fail to fetech OHLCV -> {dt_from} - {dt_to}, {symbols}")
        df_price = None

    return df_price

def price_fetch(symbol, timeframe = "day", interval = 1, dt_from: datetime = None, dt_to: datetime = None):
    #for LLM signal, use same format as previous version, index by Date, OHLCV format
    st1 = time.time()
    if dt_from:
        start = dt_from.strftime("%Y-%m-%d")
    else:
        start = None
    if dt_to:
        end = dt_to.strftime("%Y-%m-%d")
    else:
        end = None

    dt_now = datetime.now().strftime("%Y%m%d")
    try:
        price_df = read_cache(symbol, dt_from = start, dt_to = end, dt_now = dt_now)
        #Drop ticker index, and only 
        price_df.reset_index(inplace = True)

        price_df.loc[:, "date"] = price_df["date"].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x, "%Y-%m-%d")))
        colmap = {"date": "Date", "open": "Open", "high": "High", "low": "Low", "closeadj": "Close", "volume": "Volume"}
        price_df = price_df[colmap.keys()].rename(columns = colmap).set_index("Date")
        logger.info(f"** time on fetch price -> {symbol} -> {time.time() - st1}")
    except Exception as e:
        logger.warning(f"** fail to fetch price -> {symbol} -> {time.time() - st1} -> {e}")
        price_df = None

    return price_df

# def get_cache_meta(self):
#     return {
#         "latest_dt": self.cached_latest_dt,
#         "cached_root_path": self.cached_path,
#         "cached_days": self.keep_history_days,
#         "cached_tickers": self.valid_tickers,
#         "cached_sharadar_files": self.download_files,
#     }


#create Sharada dataloader inst 
# shar_inst = SharadarLoader(keep_history_days = 1 * 365)
# price_fetch = shar_inst.price_fetch

if __name__ == "__main__":
    download_ohlcv('20241112', 5*365)
    # shar_inst = SharadarLoader(keep_history_days = 100)
    # symbols = "AAPL"
    # dt_from = "2024-10-26"
    # dt_to = "2024-11-02"
    # todaydate = "2024-11-02" #pendulum.now().format('YYYYMMDD')
    # st1 = time.time()
    # d = shar_inst(symbols, dt_from, dt_to, todaydate, refresh_local=False)
    # print(f"** 1 - > {time.time() - st1}, {d}")

    # st1 = time.time()
    # d = shar_inst("QQQ,AAPL", dt_from, dt_to, todaydate)
    # print(f"** 2 -> {time.time() - st1}, {d}")

    # d = price_fetch("AAPL", dt_from = datetime(2024, 10, 1), dt_to = datetime.now())
    # # print(d.tail(2))
    # print(d.shape)
    # print(f"** 2 -> {time.time() - st1}")

    # st1 = time.time()
    # d = price_fetch("QQQ", dt_from = None, dt_to = None)
    # # print(d.tail(2))
    # print(d.shape)
    # print(f"** 3 -> {time.time() - st1}")

    # st1 = time.time()
    # d = price_fetch("NVDA", dt_from = None, dt_to = None)
    # # print(d.tail(2))
    # print(d.shape)
    # print(f"** 3=4 -> {time.time() - st1}")

    # todaydate = "20241102" #
    # st1 = time.time()
    # d = shar_inst("QQQ,AAPL", dt_from, dt_to, todaydate)
    # print(f"** 3 -> {time.time() - st1}, {d}")