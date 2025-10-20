import os
import sys
from pathlib import Path
import pickle
import logging
import copy
import pandas as pd
import shutil
import time
from functools import lru_cache
import threading
import boto3
from datetime import datetime

logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)


MAX_HIST_DAYS = None #365*10
MAX_HIST_DAYS_SENTI = 2
USE_PICKLE = True

#Cache structure
"""
root-cache:
  date:
     cache_data_file
"""
#Upper dir of project dir
DATA_CACHE_ROOT = Path(os.path.abspath(__file__)).parent.parent.parent.parent/"app_data"
DATA_CACHE_ROOT.mkdir(exist_ok = True)
CACHE_DATA_TYPE = {
  "ac_chart": "prefix cache ac_chart",
  "finnhub_fund": "prefix cache fundamental data",
  "finnhub_senti": "prefix cache sentiment data",
  "finnhub_ana": "prefix cache analyst recommendation",
  "sharadar": "price in sharadar"
}
def add_cache_type(prefix, desc = ""):
  if prefix in CACHE_DATA_TYPE:
    logger.info(f"** {prefix} already in cache. Choose another name")
    return False
  CACHE_DATA_TYPE[prefix] = desc
  logger.info(f"** {prefix} added in cache type.")
  return True

def save_data_local(data, dt, prefix, compression = "", is_pickle = True):
  """
  save data into local
  compression = zip: compress
  """
  st1 = time.time()
  pth = DATA_CACHE_ROOT/f"{dt}"
  pth.mkdir(exist_ok = True)
  if is_pickle:
    # lock = threading.Lock()
    local_name = pth/f"{prefix}.pkl"
    if Path(local_name).exists():
      # try:
      #   lock.release()
      # except:
      #   pass
      logger.info(f"** {local_name} exists. No OP")
      return True
    with open(local_name, "wb") as fo:
      pickle.dump(data, fo)
    # try:
    #   lock.release()
    # except:
    #   pass
    return True
  else:
    assert isinstance(data, pd.DataFrame), f"** data MUST be dataframe if not use pickle"
    if compression == "zip":
      local_name = pth/f"{prefix}.{compression}"
    else:
      local_name = pth/f"{prefix}.csv"
    if local_name.exists():
      logger.warning(f"** {local_name} exists. Please check logic")
      return True
    try:
      if compression == "zip":
        data.to_csv(str(local_name), sep = "\t", compression = compression)
      else:
        data.to_csv(str(local_name), sep = "\t")
      logger.info(f"** success save to local -> {dt},{prefix}, ->  {local_name}")
    except Exception as e:
      logger.warning(f"** Fail save to local -> {dt},{prefix}, ->  {local_name} -> {e}")
    
  logger.info(f"** time on save_data_local ({dt}, {prefix}, {local_name}) -> {time.time() - st1}")
  return True

@lru_cache(maxsize=8)
def load_data_local(dt, prefix, compression = "", memory_map = True, is_pickle = True):
  st1 = time.time()
  pth = DATA_CACHE_ROOT/f"{dt}"
  if is_pickle:
      local_name = pth/f"{prefix}.pkl"
      if local_name.exists():
        with open(local_name, "rb") as fo:
          data = pickle.load(fo)

        logger.info(f"** read data OK -> {local_name}, time {time.time() - st1}")

      else:
        #False = cache file not exist
        data = False
        logger.warning(f"** {local_name} exists. Please check logic")
  else:
    if compression == "zip":
      local_name = pth/f"{prefix}.{compression}"
    else:
      local_name = pth/f"{prefix}.csv"

    if local_name.exists():
      if compression == "zip":
        data = pd.read_csv(str(local_name), sep = "\t", compression = compression, memory_map = memory_map)
      else:
        data = pd.read_csv(str(local_name), sep = "\t", memory_map = memory_map)
      # for v in data.columns:
      #   if data[v].dtype == 'float64':
      #     data[v] = data[v].astype("float32")

      logger.info(f"** read data OK -> {local_name}, mem usgae {data.memory_usage(deep=True).sum()/(1024*1024)}MB")
    else:
      data = False
      logger.warning(f"** {local_name} exists. Please check logic")
  
  logger.info(f"** time on load_data_local ({dt}, {prefix}, {local_name}, {memory_map}) -> {time.time() - st1}")

  return data

def check_cache_file(dt, prefix, compression = "", memory_map = True, is_pickle = True):
  st1 = time.time()
  pth = DATA_CACHE_ROOT/f"{dt}"
  if is_pickle:
      local_name = pth/f"{prefix}.pkl"
      if local_name.exists():
        logger.info(f"** find cache {local_name} ")
        return True
      else:
        logger.info(f"** not find cache {local_name} ")
        return False
  else:
    if compression == "zip":
      local_name = pth/f"{prefix}.{compression}"
    else:
      local_name = pth/f"{prefix}.csv"

    if local_name.exists():
      logger.info(f"** find cache {local_name} ")
      return True
    else:
      logger.info(f"** not find cache {local_name} ")
      return False

# @lru_cache(maxsize=1)
def remove_cache(dt):
  pth = DATA_CACHE_ROOT/f"{dt}"
  logger.info("** path remove_cache = {pth}")
  if pth.exists():
    logger.warning(f"** DELETE all data in {pth} *** ")
    shutil.rmtree(pth)

def get_cache_info():
  return copy.deepcopy(CACHE_DATA_TYPE)

def clean_cache_keep_latest(n_latest = 2):
  data_dt = []
  for v in DATA_CACHE_ROOT.iterdir():
    try:
      nm = int(str(v).split("/")[-1])
      data_dt.append(nm)
    except:
      pass
  data_dt = sorted(data_dt, reverse=False)
  for v in data_dt[:-n_latest]:
    vnm = str(DATA_CACHE_ROOT/f"{v}")
    shutil.rmtree(vnm)
    logger.info(f"** delete fold -> {vnm}")

def get_latest_dt_aws():
  data_dt = []
  for v in DATA_CACHE_ROOT.iterdir():
    try:
      nm = int(str(v).split("/")[-1])
      data_dt.append(nm)
    except:
      pass
  latest_dt = None
  if len(data_dt) > 0:
    latest_dt = max(data_dt)

  return latest_dt


# load_data_local('20241107', 'sharadar', compression = "", memory_map = True, is_pickle = True)