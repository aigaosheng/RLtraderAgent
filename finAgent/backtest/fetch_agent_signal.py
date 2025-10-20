import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
import pandas as pd
from finAgent import LLMAgent
import numpy as np
from datetime import datetime, timedelta
import pytz
# from data_pipeline.finnhub_load import price_fetch
# from data_pipeline.sharadar_load import price_fetch
from backtest.util_metric import dt_norm

def ground_signal_label(x, threshold = 0.0):
    """"
    args: percent change
    """
    if np.isnan(x):
        return x
    if x > 0.0 and x > threshold:
        return 1
    if x < 0.0 and x < -threshold:
        return -1
    return 0

def get_finagent_action(symbol, from_dt = None, to_dt = None, backtest_output_dir = None):
    """
    Get agent action data from backtest folder, and patch with price data

    """
    cvt_signal = {
        1: "buy",
        -1: "sell",
        0: "hold"
    }
    def dt(x):
        return x.date()

    if backtest_output_dir is None:
        backtest_output_dir = str(Path(os.path.abspath(__file__)).parent.parent.parent/f"data/09_results/agent_{symbol}")

    try:
        agent = LLMAgent.load_checkpoint(backtest_output_dir + f"/agent_{symbol}")
    except Exception as e:
        print(f"** Warning: agent action output loadding -> {backtest_output_dir} -> {e}")

    action = agent.portfolio.get_action_df()
    action = action.to_pandas()
    action.rename(columns = {"direction": "action"}, inplace=True)
    # action["date"] = action["date"].apply(dt)
    action["action"] = action["action"].apply(lambda x: cvt_signal[x])
    action.set_index("date", inplace = True)
    action.index = action.index.map(lambda x:pd.Timestamp(x.strftime("%Y-%m-%d")))

    msk = ((action.index>=pd.Timestamp(datetime.strptime(from_dt, "%Y-%m-%d"))))&(action.index<=pd.Timestamp(datetime.strptime(to_dt, "%Y-%m-%d")))
    action = action[msk]
    # action.index = action.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), ("%Y-%m-%d"))))

    #validate input from_dt & to_dt MUST be among action
    print(f"** Input from_dt = {from_dt}, to_dt = {to_dt}, latest action date = {action.index[-1]}")


    return action[["action"]]

