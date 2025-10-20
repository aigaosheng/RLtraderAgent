import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent))

import pandas as pd
import pandas_ta as ta
from PIL import Image
import numpy as np
from datetime import datetime, timedelta
import io
import json
import vectorbt as vbt
import pytz
# from data_pipeline.finnhub_load import price_fetch 
from data_pipeline.sharadar_load import price_fetch

import pickle
import os
from pathlib import Path
from backtest.util_metric import ml_metric_report
from data_pipeline.utils import tz_convert
from metric_report import plot_trading_signal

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

class BacktestMetric:
    def __init__(self,):# symbol):#, from_dt:str = "2020-01-01", to_dt:str = "2024-08-28", price_df = None):
        pass
    
    def get_perf_metric(self, symbol, price_df, signal, shift = 1, perf_dt_from = None, perf_dt_to = None, direction_strategy = "longonly"):
        """
        perf_dt_from / perf_dt_to: set period to report performance metric. if None, use signal min/max.Must be amoing signal period. Otherwise, use signal range.
        """
        cvt_signal = {
            "buy": 1,
            "sell": -1,
            "hold": 0,
        }
        if not (signal.index[0] >= price_df.index[0]) and (signal.index[-1] <= price_df.index[-1]):
            raise Exception(f"** Signal datetime MUST be among price_df datetime. signal = {signal.index[0]} - {signal.index[-1]} VS price = {price_df.index[0]} - {price_df.index[-1]}")

        if perf_dt_from:
            # perf_dt_from = pytz.timezone("US/Eastern").localize(datetime.strptime(perf_dt_from,"%Y-%m-%d"))
            perf_dt_from = datetime.strptime(perf_dt_from,"%Y-%m-%d")
        else:
            perf_dt_from= signal.index[0]            
        if perf_dt_to:
            # perf_dt_to = pytz.timezone("US/Eastern").localize(datetime.strptime(perf_dt_to,"%Y-%m-%d"))
            perf_dt_to = datetime.strptime(perf_dt_to,"%Y-%m-%d")
        else:
            perf_dt_to = signal.index[-1]

        #only period price in signal
        msk = (price_df.index >= signal.index[0]) & (price_df.index <= signal.index[-1])
        msk_perf = (price_df.index >= perf_dt_from) & (price_df.index <= perf_dt_to)
        price_df = price_df[msk & msk_perf]

        #Shift signal to next day
        signal = signal.shift(shift)
        bktest_df = price_df.join(signal, how = "left").fillna(value = "None")
        entries = bktest_df["action"].apply(lambda x: True if x and x.lower() == "buy" else False)
        exits = bktest_df["action"].apply(lambda x: True if x and x.lower() == "sell" else False)
        pf = vbt.Portfolio.from_signals(
            bktest_df["close"],
            entries, 
            exits, 
            direction = direction_strategy, #'longonly', #'both', #
            fees = 0.0,
            init_cash = 10000,
            freq = '1D', 
        )

        # pf.plot(subplots='all').write_image(str(self.cache_dir/f"{self.symbol}.png"))
        metric_view_html = pf.plot(subplots='all').to_html()
        vx = pf.stats(settings = dict(freq = 'd', risk_free = 0.0)) #[TODO how to set risk_free,]
        vx.name = "metric_value"

        #report accuracy, F1, AUC..
        bktest_df["ground_direction"] = bktest_df["close"].pct_change(1).apply(ground_signal_label)
        bktest_df["direction"] = bktest_df["action"].apply(lambda x: cvt_signal.get(x, np.nan))

        perf_results = ml_metric_report(bktest_df[["ground_direction", "direction"]], "ground_direction", "direction")
        # pd.Series(perf_results).to_csv(save_to + "_acc_f1.csv", sep = "\t", index = True, header = False)
        vx["Start"] = str(vx["Start"])
        vx["End"] = str(vx["End"])
        vx["Period"] = str(vx["Period"])
        vx["Max Drawdown Duration"] = str(vx["Max Drawdown Duration"])
        vx["Avg Winning Trade Duration"] = str(vx["Avg Winning Trade Duration"])
        vx["Avg Losing Trade Duration"] = str(vx["Avg Losing Trade Duration"])

        perf_val = {
            "sharpe_ratio": round(vx["Sharpe Ratio"], 2),
            "total_return": round(vx["Total Return [%]"], 2),
            "benchmark_return": round(vx["Benchmark Return [%]"], 2),
            "view": metric_view_html,
            "eval_summary": vx.to_json(),
            "trade_record": pf.positions.records_readable.to_json(index = False),
            "acc_f1_auc": pd.Series(perf_results).to_json(),
            "eval_period": f'{perf_dt_from.strftime("%Y-%m-%d")}, {perf_dt_to.strftime("%Y-%m-%d")}',
            "eval_days": (perf_dt_to - perf_dt_from).days,
            # "backtest_period": f'{price_df.index[0].strftime("Y-%m-%d")} - {price_df.index[-1].strftime("Y-%m-%d")}'
        }
        return perf_val

def eval_finagent(symbol, dt_from, dt_to, agent_result_pth, output_pth = None, direction_strategy = "longonly"):
    from backtest.fetch_llm_signal import fetech_signal_llm_ta_fusion,fetech_signal_llm_multimodal
    from backtest.fetch_agent_signal import get_finagent_action

    source = "yfinance"

    # symbol = "QQQ"

    # dt0 = "2024-01-01" #signal.index[0].strftime("%Y-%m-%d")
    # dt1 = "2024-09-06" #signal.index[-1].strftime("%Y-%m-%d")
    dt_from_price = dt_from #datetime.strptime(dt0, "%Y-%m-%d") - timedelta(days = 365) #add more history for TA
    #"FinAgent_result/exp-llama3.1-8b-fp16price-qtrain-pricemi60-0913/test_results"
    
    # dt_from = datetime.strptime(dt0, "%Y-%m-%d")
    # dt_to = datetime.strptime(dt1, "%Y-%m-%d")


    signal = get_finagent_action(symbol, dt_from, dt_to, agent_result_pth)
    # signal.index = signal.index.map(lambda x: pytz.timezone("US/Eastern").localize(x))

    if source == "yfinance":
        price_df = pd.DataFrame()
        price_df = price_df.ta.ticker(symbol)
        price_df.reset_index(inplace = True)
        col_map = dict(map(lambda x: (x, x.lower()), list(price_df.columns)))
        price_df.rename(columns = col_map,inplace = True)
        price_df['date'] = price_df['date'].apply(lambda x: pd.Timestamp(datetime.strptime(x.strftime("%Y-%m-%d"), ("%Y-%m-%d"))))
        price_df.set_index("date", inplace = True)

        # if price_df.index[0].tz != "US/Eastern":
        #     price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), ("%Y-%m-%d"))))

    elif source == "finnhub": #dt_to=datetime.fromisoformat(dt_to)
        price_df = price_fetch(symbol, dt_from = dt_from_price, dt_to = dt_to)
        price_df.reset_index(inplace = True)
        col_map = dict(map(lambda x: (x, x.lower()), list(price_df.columns)))
        price_df.rename(columns = col_map,inplace = True)
        price_df['date'] = price_df['date'].apply(lambda x: pd.Timestamp(datetime.strptime(x.strftime("%Y-%m-%d"), ("%Y-%m-%d"))))
        price_df.set_index("date", inplace = True)    
        # price_df.rename(columns = col_map,inplace = True)
    # price_df.index = price_df.index.map(lambda x: pd.Timestamp(datetime.strptime(x.strftime("%Y-%m-%d"), ("%Y-%m-%d"))))

    # price_df.index.map(lambda x: x.strftime("%Y-%m-%d"))


    inst_backtest = BacktestMetric()

    x = inst_backtest.get_perf_metric(symbol, signal=signal["action"], price_df = price_df, perf_dt_from = dt_from, perf_dt_to = dt_to, direction_strategy=direction_strategy)

    if output_pth:
        pd.Series(json.loads(x['eval_summary'])).to_csv(f"{output_pth}/{symbol}_{dt_from}_{dt_to}_report.csv")
        pd.Series(json.loads(x['acc_f1_auc'])).to_csv(f"{output_pth}/{symbol}_{dt_from}_{dt_to}_f1_auc.csv")
        with open(f"{output_pth}/{symbol}_{dt_from}_{dt_to}_tradeview.html", "wt") as fo:
            fo.write(x['view'])

    print(x['eval_summary'])

if __name__ == "__main__":
    # symbol = "SQQQ"
    # dt_from = "2024-01-01"
    # dt_to = "2024-09-06"

    # result_pth = "FinAgent_result/exp-llama3.1-8b-f16mprice-q5train-pricemi60-0915_debug/test_results"
    # out_pth =  "FinAgent_result/exp-llama3.1-8b-f16mprice-q5train-pricemi60-0915_debug/backtest_result"
    # Path(out_pth).mkdir(parents=True, exist_ok=True)

    import yaml

    module_root_pth = Path(os.path.abspath(__file__)).parent.parent.parent
    with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
        log_cfg = yaml.safe_load(fp)
    agent_cfg_path = str(module_root_pth/"config/config.toml")

    rt_pth = Path(log_cfg["finagent_result_root"])
    backtest_out_pth = rt_pth/"backtest_result"
    backtest_out_pth.mkdir(exist_ok=True, parents=True)

    ##
    test_results_path = rt_pth/log_cfg["test_checkpoint_path"]
    # test_results_path = Path("FinAgent_result/09-23-debug-r1-query-topk3/test_checkpoint")

    llm_model_type = log_cfg["llm_model_type"]
    
    print(f"** Evaluate result from test_results_path = {test_results_path}")

    out_pth =  test_results_path.parent/"backtest_result"
    out_pth.mkdir(parents=True, exist_ok=True)

    symbols = log_cfg["symbol"] #["TSLA"] #
    for symbol in symbols.split(","):
        symbol = symbol.upper().strip()
        from_dt_train = log_cfg["start_time_train"] #"2024-01-01" #"2024-01-01"
        to_dt_train = log_cfg["end_time_train"]  #"2024-01-20" #"2024-04-30"
        from_dt = log_cfg["start_time_test"] #"2024-05-01" #"2024-05-01"
        to_dt = log_cfg["end_time_test"] #"2024-05-20"

        eval_finagent(symbol, from_dt, to_dt, str(test_results_path), str(out_pth), direction_strategy = log_cfg["evaluation_strategy"]) 

        #plot signal
        # try:
        #     saved_file = f"{str(out_pth)}/{symbol}_{from_dt_train}_{to_dt}_signal"
        #     plot_trading_signal(symbol, from_dt_train = from_dt_train, to_dt_train = to_dt_train, from_dt = from_dt, to_dt = to_dt, backtest_output_dir = str(test_results_path), save_to = saved_file, enable_signal_filter = False, source=log_cfg["price_source"])       
        # except:
        #     pass
