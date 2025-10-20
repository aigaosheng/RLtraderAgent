import sys
sys.path.append('/home/gs/work/aitrading/mlq')
import pandas as pd
from datetime import datetime
import pickle
from pathlib import Path

from sharadar_load import download_all

def get_pkl_file(data_tag):
    for v in pkl_data_names:
        if v.name.startswith(data_tag):
            return v
    return False

dt_now = datetime.now().strftime('%Y-%m-%d')
# rsp = download_all(dt_now, price_only = True)

latest = ''.join(dt_now.split('-'))
app_data_pth = f"/home/gs/work/aitrading/app_data/{latest}"

pkl_data_names = list(Path(app_data_pth).glob("*.pkl"))
df_stock = []
cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume',	'closeadj']	
for fln in pkl_data_names:
    fln = str(fln)
    if 'SHARADAR_SEP_2' in fln or 'SHARADAR_SFP_2' in fln:
        with open(fln, "rb") as fo:
            d = pickle.load(fo)[cols]
            df_stock.append(d)
df_stock = pd.concat(df_stock).dropna()
df_stock = df_stock.set_index(['date', 'ticker']).sort_index()
tickers = list(df_stock.index.get_level_values(1).unique())
with open(app_data_pth + '/sharadar.pkl', 'wb') as fo:
    pickle.dump([dt_now, df_stock, tickers], fo)

print(df_stock.tail(4))