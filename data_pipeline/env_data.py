# from finnhub_load import price_fetch
from data_pipeline.sharadar_load import price_fetch

from get_news import fetch_news_benzinga
from get_sec import fetch_sec_report
from  typing import List
from datetime import datetime, timedelta
import pickle
import pandas as pd

def prepare_env_data(symbols: List[str], from_dt: str = "2024-01-01", to_dt: str = "2024-07-23", news_life_days = 3, sec_life_days = 180):
    """
    """
    from_dt = datetime.fromisoformat(from_dt)
    to_dt = datetime.fromisoformat(to_dt)

    def ohlcv(x):
        data = price_fetch(x, dt_from = from_dt, dt_to = to_dt)
        data["symbol"] = [x] * data.shape[0]
        data = data.tz_localize("US/Eastern").reset_index()
        return data
    
    def align_doc(symbol, dt_list, docs_df, text_field, output_field):
        out = pd.DataFrame(index = dt_list, columns=["symbol", output_field])
        dt1 = dt_list[0]
        docs_daily = []
        for k, dt in enumerate(dt_list):
            dmsk = (docs_df.index >= dt1) & (docs_df.index < dt)
            ddoc = docs_df[dmsk]
            if len(ddoc):
                docs_daily.append(ddoc[text_field].to_list())
            else:
                docs_daily.append([""])
            dt1 = dt_list[k]
        out["symbol"] = [symbol] * out.shape[0]
        out[output_field] = docs_daily
        return out

    price_df_stack = map(ohlcv, symbols)
    price_df = pd.concat(price_df_stack, axis = 0).sort_values(by = "Date").set_index(["symbol", "Date"])

    from_dt_nws = from_dt + timedelta(days = -news_life_days)
    news_df = fetch_news_benzinga(symbols, dt_from = from_dt_nws, dt_to = to_dt)

    align_context = []
    tmp_df = []
    for sym in symbols:
        try:
            dd = align_doc(sym, price_df.loc[sym].index, news_df.loc[sym], "text_clean", "news")
        except:
            dd = pd.DataFrame(index = price_df.loc[sym].index, columns=["symbol", "news"])
            dd["symbol"] =[sym] * price_df.loc[sym].shape[0]
            dd["news"] = [[]] * price_df.loc[sym].shape[0]
        dd.reset_index(inplace = True)
        tmp_df.append(dd)
    tmp_df = pd.concat(tmp_df).set_index(["symbol", "Date"])
    align_context.append(tmp_df)

    from_dt_sec = from_dt + timedelta(days = -sec_life_days)
    sec_df = fetch_sec_report(symbols, dt_from = from_dt_sec, dt_to = to_dt)
    tmp_df = []
    for sym in symbols:
        try:
            dd = align_doc(sym, price_df.loc[sym].index, sec_df.loc['10-K'].loc[sym], "summary", "filing_k")
            dd["filing_k"] = dd["filing_k"].apply(lambda x: "\n".join(x))
        except:
            dd = pd.DataFrame(index = price_df.loc[sym].index, columns=["symbol", "filing_k"])
            dd["symbol"] =[sym] * price_df.loc[sym].shape[0]
            dd["filing_k"] = [""] * price_df.loc[sym].shape[0]
        dd.reset_index(inplace = True)
        tmp_df.append(dd)
    tmp_df = pd.concat(tmp_df).set_index(["symbol", "Date"])
    align_context.append(tmp_df)

    tmp_df = []
    for sym in symbols:
        try:
            dd = align_doc(sym, price_df.loc[sym].index, sec_df.loc['10-Q'].loc[sym], "summary", "filing_q")
            dd["filing_q"] = dd["filing_q"].apply(lambda x: "\n".join(x))
        except:
            dd = pd.DataFrame(index = price_df.loc[sym].index, columns=["symbol", "filing_q"])
            dd["symbol"] =[sym] * price_df.loc[sym].shape[0]
            dd["filing_q"] = [""] * price_df.loc[sym].shape[0]
        dd.reset_index(inplace = True)
        tmp_df.append(dd)
    tmp_df = pd.concat(tmp_df).set_index(["symbol", "Date"])
    align_context.append(tmp_df)
    
    price_df = price_df.join(align_context, how="inner").reset_index().set_index("Date")

    return price_df

def formated_env_data(price_df: pd.DataFrame, save_to: str):
    records = {}
    for dt in price_df.index:
        vv = price_df.loc[dt]
        records[dt] = {
                "price": dict(zip(vv["symbol"], vv["Close"])),
                "filing_k": dict(zip(vv["symbol"], vv["filing_k"])),
                "filing_q": dict(zip(vv["symbol"], vv["filing_q"])),
                "news": dict(zip(vv["symbol"], vv["news"])),
        }

    with open(save_to, "wb") as fp:
        pickle.dump(records, fp)

if __name__ == "__main__":
    symbols = ["AAPL", "NVDA", "GOOG", "TSLA"] #["PEGA", "AAPL"]# 
    dt_from = "2023-01-02"
    dt_to = "2024-07-24"
    saved_file = f"/Users/shenggao/work/FinMem-LLM-StockTrading/data/03_model_input/{'_'.join(symbols)}_{dt_from}_{dt_to}.pkl"
    x = prepare_env_data(symbols, dt_from, dt_to)
    formated_env_data(x, saved_file)
    print(x.head(3))
