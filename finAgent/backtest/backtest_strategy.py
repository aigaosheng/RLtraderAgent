import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
import pandas as pd
import pandas_ta as ta
from PIL import Image
import numpy as np
from datetime import datetime, timedelta
import io
import json
import vectorbt as vbt
import pytz
from priceLoader.finnhub_load import price_fetch 
from tech_signal.price2ti import *
from opt_strategy.backtest_report import BacktestMetric

import pickle
import os
from pathlib import Path
import toml
import copy

from opt_strategy.fetch_llm_signal import fetech_signal_llm_ta_fusion,fetech_signal_llm_multimodal, fetech_llm_signal_v2_stock_pool_staging, fetech_llm_signal_v2_staging

# fetech_llm_signal_v2_staging("A")

LLM_SIGNAL_CFG = {
    # "llm_v2": {
    #     "func": fetech_signal_llm_ta_fusion,
    #     "args": {
    #         "symbol": "{symbol}",
    #         "model_name": "gpt-4o-mini", #"llama3.1:70b-instruct-q4_K_M", #
    #         "input_source": "ta+news", #"ta_fund_senti_analyst", #"ta+news", #"ta",
    #     },
    # },

    "llm_v2_staging": {
        "func": fetech_llm_signal_v2_staging,
        "args": {
            "symbol": "{symbol}",
            # "model_name": "gpt-4o-mini", #"llama3.1:70b-instruct-q4_K_M", #
            # "input_source": "ta_fund_senti_analyst", #"ta+news", #"ta",
        },
    },

    "llm_v1": {
        "func": fetech_signal_llm_multimodal,
        "args": {
            "symbol": "{symbol}",
            # "model_name": "gpt-4o-mini", 
            # "input_source": "ta",
        },
    },
}

def BacktestStartegy(
    symbol: str, 
    dt_from: str = "2024-01-01", 
    dt_to: str = "2024-08-28", 
    dt_from_perf: str = None, #performance calculation duration
    dt_to_perf: str = None,
    config_file = None, #get keys of ta, i.e. desc
    include_llm_signal: str = False,
    include_TA_signal: str = False,
):
    if not include_llm_signal and not include_TA_signal:
        raise Exception(f"** include_llm_signal and include_TA_signal MUST choose 1")
    
    if dt_from_perf is None:
        dt_from_perf = dt_from

    if dt_to_perf is None:
        dt_to_perf = dt_to

    if include_llm_signal:
        llm_signal_stack = []
        for ky, kv2 in LLM_SIGNAL_CFG.items():
            kv = copy.deepcopy(kv2)
            kv["args"]["symbol"] = kv["args"]["symbol"].format(symbol = symbol)
            llm_signal_v1 = kv["func"](**kv["args"]) 

            if dt_from_perf:
                dt_from_perf = max(llm_signal_v1.index[0], pytz.timezone("US/Eastern").localize(datetime.strptime(dt_from_perf, "%Y-%m-%d"))).strftime("%Y-%m-%d")
            else:
                dt_from_perf = llm_signal_v1.index[0].strftime("%Y-%m-%d")

            if dt_to_perf:
                dt_to_perf = min(llm_signal_v1.index[-1], pytz.timezone("US/Eastern").localize(datetime.strptime(dt_to_perf, "%Y-%m-%d"))).strftime("%Y-%m-%d")
            else:
                dt_to_perf = llm_signal_v1.index[-1].strftime("%Y-%m-%d")
            llm_signal_stack.append({
                "action": copy.deepcopy(llm_signal_v1),
                "name": ky,
                "desc": ky + "_" + kv["args"].get("model_name", "") + "_" + kv["args"].get("input_source", "")
            })
    
    ta_config = toml.load(config_file)

    #fetch price data and extract signal
    if include_TA_signal:
        dt0 = datetime.strptime(dt_from_perf, "%Y-%m-%d") - timedelta(days = 365) #for 200-d 
    else:
        dt0 = datetime.strptime(dt_from_perf, "%Y-%m-%d")

    if True:    
        price_df = price_fetch(symbol, dt_from = dt0, dt_to = datetime.strptime(dt_to_perf, "%Y-%m-%d"))
        if price_df.index[0].tzinfo.zone != "US/Eastern" and price_df.index[0].tzinfo.zone:
            price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), '%Y-%m-%d')))

        # price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(x))
        col_map = dict(map(lambda x: (x, x.lower()), list(price_df.columns)))
        price_df.rename(columns = col_map,inplace = True)
    else:
        df = pd.DataFrame()
        df = df.ta.ticker(symbol)
        col_map = dict(map(lambda x: (x, x.lower()), list(df.columns)))
        df.rename(columns = col_map, inplace = True)
        msk = (df.index >= pytz.timezone("US/Eastern").localize(dt0)) & (df.index <= pytz.timezone("US/Eastern").localize(datetime.strptime(dt_to_perf, "%Y-%m-%d")))
        price_df = df[msk][["open","high","low","close","volume"]]
        # print(df.tail(3))


    #do backtest
    #do back test
    inst_backtest = BacktestMetric() #symbol, from_dt = dt_from, to_dt = dt_to, cache_dir_root = None)
    # price_df = inst_backtest.price_df
    backtest_metric_summary = []

    if include_TA_signal:
        backtest_ta_key = {}
        for cat, ta_list_cfg in ta_config.items():
            if cat == "pivots":
                continue
            for ta_name, ta_cfg in ta_list_cfg.items():            
                desc = ta_cfg["desc"] if isinstance(ta_cfg["desc"], list) else [ta_cfg["desc"]]
                args = ta_cfg["args"] if isinstance(ta_cfg["args"], list) else [ta_cfg["args"]]
                for args_now, desc_now in zip(args, desc):
                    backtest_ta_key[desc_now] = (cat, args_now, ta_name)

        ta_signal = price2techIndicator(symbol, price_df, ta_config)

        # action_vote = []
        ct = 0
        for ky, kv in backtest_ta_key.items():
            cat, args, ta_name = kv
            tv = ta_signal[cat]
            tv = tv[tv["desc"] == ky]
            if not tv.index.is_monotonic_increasing:
                tv = tv.sort_index(ascending = True)
            if dt_from_perf and dt_to_perf:
                msk = (tv.index >= dt_from_perf) & (tv.index <= dt_to_perf)
                tv = tv[msk]
            mm2 = inst_backtest.get_perf_metric(symbol, signal=tv["action"], price_df = price_df, shift = 1, perf_dt_from=dt_from_perf, perf_dt_to=dt_to_perf)
            mm = {}
            mm["symbol"] = symbol
            mm["ta_name"] = ta_name
            mm["ta_desc"] = ky
            mm.update(mm2)
            mm["ta_param"] = args
            # mm["eval_period"] = f"{dt_from}, {dt_to}"
            # mm["eval_days"] = (datetime.fromisoformat(dt_to) - datetime.fromisoformat(dt_from)).days
            backtest_metric_summary.append(mm)

    if include_llm_signal:
        for llmsignal in llm_signal_stack:
            msk = (llmsignal["action"].index >= pytz.timezone("US/Eastern").localize(datetime.strptime(dt_from_perf, "%Y-%m-%d"))) & (llmsignal["action"].index <= pytz.timezone("US/Eastern").localize(datetime.strptime(dt_to_perf, "%Y-%m-%d")))
            llmsignal["action"] = llmsignal["action"][msk]
            mm2 = inst_backtest.get_perf_metric(symbol, signal = llmsignal["action"], price_df = price_df, shift = 1, perf_dt_from = dt_from_perf, perf_dt_to=dt_to_perf)
            mm = {}
            mm["symbol"] = symbol
            mm["ta_name"] = llmsignal["name"]
            mm["ta_desc"] = llmsignal["desc"]
            mm.update(mm2)
            mm["ta_param"] = f'LLM miss datapoint: llm-{llmsignal["action"].shape[0]}, {price_df.shape[0]}' if llmsignal["action"].shape[0] < price_df.shape[0] else "OK"
            # mm["eval_period"] = f"{dt_from_perf}, {dt_to_perf}"
            # mm["eval_days"] = (datetime.fromisoformat(dt_to_perf)-datetime.fromisoformat(dt_from_perf)).days
            backtest_metric_summary.append(mm)


    backtest_metric_summary = pd.DataFrame(backtest_metric_summary)

    return backtest_metric_summary, dt_from_perf, dt_to_perf

if __name__ == "__main__":
    config_file = "/Users/shenggao/work/PilotAI-stockSignal/src/llmsignal_v2/config_ta.toml"
    output_fold = "/Users/shenggao/work/FinAgent_result/llm-v2-vs-v1"

    #get backtest stock
    sp500 = pd.read_csv("/Users/shenggao/work/PilotAI-data/data/index_component/constituents-sp500.csv")

    import random
    nstock = 200
    # backtest_stock = ["QQQ", "SPY", "SQQQ", "AAPL", "TSLA", "NVDA", "MSFT", "META"]
    db_tickers = fetech_llm_signal_v2_stock_pool_staging()
    sp500 = list(filter(lambda x: x in db_tickers, sp500["Symbol"]))
    # random.seed(1024)
    # random.shuffle(db_tickers)
    # for v in db_tickers:
    #     if len(backtest_stock) >= nstock:
    #         break
    #     backtest_stock.append(v)
    # db_tickers = ['QQQ', 'SPY', 'SQQQ', 'AAPL', 'TSLA', 'NVDA', 'MSFT', 'META', 'TV', 'VEON', 'MKOR', 'ACI', 'ONB', 'SUPN', 'HIDV', 'ARL', 'PRTA', 'GLBE', 'CWD', 'UJAN']

    symbols = sp500[:nstock] #["AAPL"] #"QQQ"] #, "SPY", "A", "NVDA", "GOOG", "AAPL", "TSLA", "MSFT"]
    timeframe = "D" 
    dt_to = "2024-09-02" #datetime.fromisoformat(dt_to)
    # dt_from = "2020-01-01" #dt_to - timedelta(days = window_len)
    days = 365 * 1
    dt_from = (datetime.fromisoformat(dt_to) - timedelta(days = days)).strftime("%Y-%m-%d")

    dt_from_used = None 
    dt_to_used = None

    eval_report_overall = []
    n_data_miss = []
    for symbol in symbols:
        try:
            eval_report_df, dt_from_used, dt_to_used = BacktestStartegy(symbol, dt_from, dt_to, config_file = config_file, include_llm_signal=True)
            output_fold_sub = Path(output_fold)/symbol
            output_fold_sub.mkdir(exist_ok = True, parents = True)
            for _, v in eval_report_df.iterrows():
                html_file = f"{output_fold_sub}/{symbol}_view_{dt_from_used}_{dt_to_used}_{v['ta_desc']}.html"
                with open(html_file, "wt") as fp:
                    fp.write(v["view"])
            eval_report_df.drop(columns = "view", inplace = True)
            output_report_file = f"{output_fold_sub}/{symbol}_report_{dt_from_used}_{dt_to_used}.csv"
            eval_report_df.to_csv(output_report_file, sep="\t", header = True, index=False)

            eval_report_overall.append(eval_report_df)
        except:
            logger.info(f"***** Data not available -> {symbol}")
            n_data_miss.append(symbol)

    output_report_file = f"{output_fold}/overall_report_{dt_from_used}_{dt_to_used}.csv" 
    eval_report_overall = pd.concat(eval_report_overall, axis = 0)
    eval_report_overall.to_csv(output_report_file, sep="\t", header = True, index=False)

    logger.info(f"***** Data not available -> {n_data_miss}")
