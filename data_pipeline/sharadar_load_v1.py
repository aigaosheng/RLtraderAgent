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

logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level = logging.INFO)
logger = logging.getLogger(__name__)

AWS_ACCESS_KEY_ID_PRICE=""
AWS_SECRET_ACCESS_KEY_PRICE=""
AWS_BUCKET_PRICE=""

class SharadarLoader:
    def __init__(self, max_retries = 1, keep_history_days = None):
        # Initialize S3 client (leave credentials out when running on EC2 with proper IAM role)
        access_key_id = os.getenv("AWS_ACCESS_KEY_ID_PRICE", AWS_ACCESS_KEY_ID_PRICE)
        secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY_PRICE", AWS_SECRET_ACCESS_KEY_PRICE)
        bucket = os.getenv("AWS_BUCKET_PRICE", AWS_BUCKET_PRICE)
        if not access_key_id or not secret_access_key or not bucket:
            raise Exception(f"** Set AWS access key and ID in env, AWS_ACCESS_KEY_ID_PRICE, AWS_SECRET_ACCESS_KEY_PRICE, AWS_BUCKET_PRICE")
        
        self.s3 = boto3.client(
            "s3", 
            aws_access_key_id = access_key_id,
            aws_secret_access_key = secret_access_key
        )
        self.bucket = bucket
        self.max_retries = max_retries  # 2 hours / 1 minute per try
        # self.cached_ohlcv = None
        # self.cached_latest_dt = None
        #Set based on project code structure. Outside of project root dir
        self.cached_path = Path(os.path.dirname(os.path.abspath(__file__))).parent.parent/"app_data"
        logger.info(f"** cache root -> {self.cached_path}")
        #
        # if self.cached_path.exists():
        #     shutil.rmtree(str(self.cached_path))

        self.cached_path.mkdir(exist_ok = True) 
        self.keep_history_days = keep_history_days
        # self.valid_tickers = {}
        self.download_files = []

    def get_latest_dt_aws(self):
        st1 = time.time()
        contents = [meta.get("Key") for meta in self.s3.list_objects(Bucket = self.bucket).get("Contents")] 
        logger.info(f"** time on connect AWS -> {time.time() - st1}")
        logger.info(f"** # of contents -> {len(contents)}, e.g. {contents[0]}")
        folders = {path.split("/") [0] for path in contents if "/" in path}
        logger.info(f"** folders -> {folders}")
        latest = max(name for name in folders if name.isdigit() and len(name) == 8)
        logger.info(f"** latest -> {latest}")
        flt_cont = list(filter(lambda x: x.startswith(latest + "/") and x.endswith(".zip") and ("SHARADAR_SEP_2" in x or "SHARADAR_SFP_2" in x), contents))
        flt_cont = sorted(flt_cont)

        return latest, flt_cont

    @lru_cache(maxsize = 1)
    def download_ohlcv(self, latest, i_contents):
        """
        current_dt: any str, which only function as a trig signal. If value is not cached, then redownload. Normally use current date. So first request in a new day trig.
        refresh_local: bool. True: delete local folder if exists (i.e. download from AWS and update data). False: for local debug to reduce download time. Default: True (production)
        """
        contents = json.loads(i_contents)
        for _ in range(self.max_retries):
            # Fetch S3 objects                                    
            self.download_files = []
            try:
                cur_pth = self.cached_path/f"{latest}"
                # if cur_pth.exists():
                #     shutil.rmtree(str(cur_pth))
                cur_pth.mkdir(exist_ok = True)

                # Download files
                df_stack = []
                for source in contents:
                    dest = cur_pth/source.split("/")[-1]
                    st1 = time.time()
                    if not dest.exists():
                        self.s3.download_file(self.bucket, source, dest)
                        logger.info(f"** time on download_file -> {source} -> {dest} -> {time.time() - st1}")
                    else:
                        logger.info(f"** download_file already done")

                    st1 = time.time()
                    dftmp = self.cache_read_csv(dest)
                    logger.info(f"** time on read_csv -> {time.time() - st1}")
                    df_stack.append(dftmp)
                
                for v in self.cached_path.iterdir():
                    if not str(v).endswith(f'/{latest}'):
                        shutil.rmtree(str(v))
                        logger.info(f"** delete old download files -> {v}")
                #
                cached_ohlcv = pd.concat(df_stack)
                if self.keep_history_days:
                    first_day = (datetime.strptime(cached_ohlcv['date'].max(), "%Y-%m-%d") - timedelta(days = self.keep_history_days)).strftime("%Y-%m-%d")
                    msk = cached_ohlcv["date"] >= first_day
                    cached_ohlcv = cached_ohlcv[msk]
                valid_tickers = set(cached_ohlcv["ticker"].unique())

                cols = ["open",	"high",	"low", "close", "volume", "closeadj"]
                cached_ohlcv = cached_ohlcv.dropna().set_index(["date", "ticker"]).sort_index()[cols]
                # self.cached_latest_dt = latest
                logger.info("** cache ready")

                return cached_ohlcv, valid_tickers
            except Exception as e:
                logger.info(f"** S3 download fail -> {e}")
                return None, None
            
    @lru_cache(maxsize=2)
    def cache_read_csv(self, dest):
        dftmp = pd.read_csv(dest, compression = "zip", header = 0, sep=',', quotechar='"')
        return dftmp

    def read_cache(self, symbols: str, dt_from: str = "2024-10-01", dt_to: str = "2024-10-10", dt_now: str = datetime.now().strftime("%Y-%m-%d"), refresh_local = True):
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
            latest_dt, contents = self.get_latest_dt_aws()
            if refresh_local or not all(map(lambda x: Path(x).exists(), contents)):
                cached_ohlcv, valid_tickers = self.download_ohlcv(latest_dt, json.dumps(contents))
                logger.info(f"** time on download_ohlcv -> {time.time() - st1}")
            else:
                logger.info(f"** Use local saved  download_ohlcv ")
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
    
    def price_fetch(self, symbol, timeframe = "day", interval = 1, dt_from: datetime = None, dt_to: datetime = None):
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

        dt_now = datetime.now().strftime("%Y-%m-%d")
        try:
            price_df = self.read_cache(symbol, dt_from = start, dt_to = end, dt_now = dt_now, refresh_local = False)
            #Drop ticker index, and only 
            price_df.reset_index(inplace = True)

            price_df["date"] = price_df["date"].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x, "%Y-%m-%d")))
            colmap = {"date": "Date", "open": "Open", "high": "High", "low": "Low", "closeadj": "Close", "volume": "Volume"}
            price_df = price_df[colmap.keys()].rename(columns = colmap).set_index("Date")
            logger.info(f"** time on fetch price -> {symbol} -> {time.time() - st1}")
        except:
            logger.warning(f"** fail to fetch price -> {symbol} -> {time.time() - st1}")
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
shar_inst = SharadarLoader(keep_history_days = 3 * 365)
price_fetch = shar_inst.price_fetch

if __name__ == "__main__":
    # shar_inst = SharadarLoader(keep_history_days = 100)
    symbols = "AAPL"
    dt_from = "2024-10-26"
    dt_to = "2024-11-02"
    todaydate = "2024-11-02" #pendulum.now().format('YYYYMMDD')
    st1 = time.time()
    # d = shar_inst(symbols, dt_from, dt_to, todaydate, refresh_local=False)
    # print(f"** 1 - > {time.time() - st1}, {d}")

    st1 = time.time()
    # d = shar_inst("QQQ,AAPL", dt_from, dt_to, todaydate)
    # print(f"** 2 -> {time.time() - st1}, {d}")

    d = shar_inst.price_fetch("AAPL", dt_from = datetime(2024, 10, 1), dt_to = datetime.now())
    print(d.tail(2))
    print(d.shape)

    d = shar_inst.price_fetch("AAPL", dt_from = None, dt_to = None)
    print(d.tail(2))
    print(d.shape)

    # todaydate = "20241102" #
    # st1 = time.time()
    # d = shar_inst("QQQ,AAPL", dt_from, dt_to, todaydate)
    # print(f"** 3 -> {time.time() - st1}, {d}")