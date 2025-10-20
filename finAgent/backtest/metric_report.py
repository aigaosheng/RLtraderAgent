import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
import pandas as pd
import pandas_ta as ta
from PIL import Image
import mplfinance as mpf
from finAgent import LLMAgent
import numpy as np
from datetime import datetime, timedelta
import io
import json
import vectorbt as vbt
import pytz
# from data_pipeline.finnhub_load import price_fetch
from data_pipeline.sharadar_load import price_fetch
from backtest.util_metric import ml_metric_report

# from finAgent.utils.fetch_mkt_intelli import fetch_price_intelli

# def ml_metric_report(label_pred_df, true_col = "Ground_Direction", pred_col = "Direction"):
#     from sklearn import metrics
#     import numpy as np
#     from collections import OrderedDict

#     label_pred_df = label_pred_df.dropna()
#     label_pred_df[true_col] = label_pred_df[true_col].astype("int32")
#     label_pred_df[pred_col] = label_pred_df[pred_col].astype("int32")
#     label_set = {1: "buy", 0: "hold", -1: "sell"}

#     report = OrderedDict()
#     report[f"#total_samples"] = label_pred_df.shape[0]
#     for k, tag in label_set.items():
#         true_result = (label_pred_df[true_col] == k).astype("int32").sum()
#         report[f"#true_{tag}"] = true_result
#         pred_result = (label_pred_df[pred_col] == k).astype("int32").sum()
#         report[f"#pred_{tag}"] = pred_result

#     for k, tag in label_set.items():
#         true_result = (label_pred_df[true_col] == k).astype("int32")
#         if true_result.sum() > 0:
#             pred_result = (label_pred_df[pred_col] == k).astype("int32")
#             report[f"Acc_{tag}"] = round(metrics.accuracy_score(true_result, pred_result), 4)
#             report[f"P_{tag}"] = round(metrics.precision_score(true_result, pred_result, zero_division = np.nan), 4)
#             report[f"R_{tag}"] = round(metrics.recall_score(true_result, pred_result, zero_division = np.nan), 4)
#             report[f"F1_{tag}"] = round(metrics.f1_score(true_result, pred_result, zero_division = np.nan), 4)
#             report[f"AUC_{tag}"] = round(metrics.roc_auc_score(true_result, pred_result), 4)

#     report[f"Acc"] = round(metrics.accuracy_score(label_pred_df[true_col], label_pred_df[pred_col]), 4)
#     report[f"F1_macro"] = round(metrics.f1_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro", zero_division = np.nan), 4)
#     try:
#         report[f"AUC_macro"] = round(metrics.roc_auc_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro"), 4)
#     except:
#         pass
    
#     return report

def plot_trading_signal(symbol, from_dt_train = None, to_dt_train = None, from_dt = None, to_dt = None, backtest_output_dir = None, save_to = None, enable_signal_filter = True, source = "finnhub"):
    """
    from_dt_train / to_dt_train: train date range
    from_dt / to_dt: backtest date range,
    """
    def dt(x):
        return x.date()
    
    #get finAgent
    price_df = get_finagent_action(symbol, from_dt_train, to_dt , backtest_output_dir, source=source)

    col_map = dict(map(lambda x: (x, x.title()), price_df.columns))
    price_df = price_df.rename(columns = col_map)

    buy_col = "Buy"
    sell_col = "Sell"
    if enable_signal_filter:
        if from_dt_train and to_dt_train:
            msk = (price_df.index >= from_dt_train) & (price_df.index <= to_dt_train)
            price_df_tr = price_df[msk]
            price_df_tr = trading_signal_postprocess(price_df_tr, holding_win_thresh = 5, buy_win_thresh = 3)
            msk = price_df.index > to_dt_train
            price_df_eval = price_df[msk]
            price_df_eval = trading_signal_postprocess(price_df_eval, holding_win_thresh = 5, buy_win_thresh = 3)
            price_df = pd.concat([price_df_tr, price_df_eval], axis = 0)
        else:
            price_df = trading_signal_postprocess(price_df, holding_win_thresh = 5, buy_win_thresh = 3)
        buy_col = "Buy_filter"
        sell_col = "Sell_filter"
                        
    price_df["Buy"] = np.where(price_df[buy_col], 1, np.nan) * 0.98  * price_df['Low']
    price_df["Sell"] = np.where(price_df[sell_col], 1, np.nan) * 1.02  * price_df['High']
    #
    dates_df = pd.DataFrame(price_df.index, columns = ["Date"])
    if from_dt_train:
        assert to_dt_train is not None, f"*** to_dt_train MUST be provided when from_dt_train available"

    train_area = {}
    if from_dt_train and to_dt_train:
        buy_date = pd.Timestamp(from_dt_train)
        sell_date = pd.Timestamp(to_dt_train)

        rngv = pd.notnull(dates_df[(dates_df >= buy_date) & (dates_df <= sell_date) ])['Date'].values

        y1v = price_df['High'].max() #values
        y2v  = price_df['Low'].min()

        train_area = dict(y1 = y1v, y2 = y2v, where = rngv, alpha = 0.1, color = 'b')

    test_area = {}
    if from_dt and to_dt:
        buy_date = pd.Timestamp(from_dt)
        sell_date = pd.Timestamp(to_dt)

        rngv = pd.notnull(dates_df[(dates_df >= buy_date) & (dates_df <= sell_date) ])['Date'].values

        y1v = price_df['High'].max() #values
        y2v  = price_df['Low'].min()

        test_area = dict(y1 = y1v, y2 = y2v, where = rngv, alpha = 0.1, color = 'g')

    apd = [
        mpf.make_addplot(price_df["Buy"], scatter=True, markersize = 80, marker=r'$\Uparrow$', color='black'),
        mpf.make_addplot(price_df["Sell"], scatter=True, markersize = 80, marker=r'$\Downarrow$', color='dimgray'),
    ]

    fig, axs = mpf.plot(price_df, 
                        title = f"{symbol}: BUY/SELL/HOLD Prediction (Light-blue marked range: train)", 
                        type = 'candle', 
                        volume = False, 
                        addplot = apd, 
                        style = "yahoo", 
                        returnfig = True,
                        figsize = (9, 6), #(12, 9), #(w, h)
                        # figscale = 1.5,
                        fill_between = [train_area, test_area],
                    )
    # buf = io.BytesIO()
    # fig.savefig(buf, bbox_inches = 'tight', dpi = 200)
    # buf.seek(0)
    # img = Image.open(buf)
    if save_to:
        fig.savefig(save_to + ".png", bbox_inches = 'tight', dpi = 200)
    # else:
    #     img.show()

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

def get_finagent_action(symbol, from_dt = None, to_dt = None, backtest_output_dir = None, source = "finnhub"):
    """
    Get agent action data from backtest folder, and patch with price data

    """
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
    action["date"] = action["date"].apply(dt)

    #validate input from_dt & to_dt MUST be among action
    print(f"** Input from_dt = {from_dt}, to_dt = {to_dt}, latest action date = {action.date.iloc[-1]}")
    # from_dt, to_dt = str(action.date.iloc[0]), str(action.date.iloc[-1])
    # print(f"** Predicted from_dt = {from_dt}, to_dt = {to_dt}")
    #    
    next_trade_day = action.date.iloc[-1]
    while True:
        next_trade_day += timedelta(days = 1)
        if (next_trade_day.weekday() >= 0) & (next_trade_day.weekday() <= 4):
            break
    next_trade_day_action = action["direction"].iloc[-1]
    print(f"Predict next day = {next_trade_day}, action = {next_trade_day_action}")
    #Expand to next trading day to show signal. BUT METRIC NEED remove
    #

    action.set_index("date", inplace = True)
    action["direction"] = action["direction"].shift(1) #move signal to next day

    if source == "yfinance":
        price_df = pd.DataFrame()
        price_df = price_df.ta.ticker(symbol)
    elif source == "finnhub": #dt_to=datetime.fromisoformat(dt_to)
        price_df = price_fetch(symbol, timeframe = "D", dt_from = datetime.fromisoformat(from_dt), dt_to = datetime.fromisoformat(to_dt))

        if price_df.index[0].tzinfo.zone != "US/Eastern" and price_df.index[0].tzinfo.zone:
            price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), '%Y-%m-%d')))

        # price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(x))
    else:
        raise Exception("Data source only support yfinance or finnhub")

    price_df.index = price_df.index.map(dt)
    msk = ((price_df.index>=datetime.fromisoformat(from_dt).date())&(price_df.index<=datetime.fromisoformat(to_dt).date()))
    price_df = price_df[msk][["Open", "High", "Low", "Close", "Volume"]]
    # .tail(200)[["Open", "High", "Low", "Close", "Volume"]]

    price_df["ground_direction"] = price_df["Close"].pct_change(1).apply(ground_signal_label)
    price_df = price_df.join(action, how = "left")

    # d1 = pd.DataFrame({"date": [next_trade_day], 
    #                    "symbol": [symbol], 
    #                    "Open": [price_df["Open"].iloc[-1]], 
    #                    "High": [price_df["High"].iloc[-1]], 
    #                    "Low": [price_df["Low"].iloc[-1]], 
    #                    "Close": [price_df["Close"].iloc[-1]], 
    #                    "Volume": [price_df["Volume"].iloc[-1]],
    #                    "direction": [next_trade_day_action],

    #     }
    # ).set_index("date") 
    # price_df = pd.concat([price_df, d1], axis = 0)

    price_df.index = price_df.index.map(pd.Timestamp)

    price_df["buy"] = np.where((price_df['direction'] == 1), 1, 0)
    # price_df["buy"] = price_df["buy"].shift(1)
    price_df["sell"] = np.where((price_df['direction'] == -1), 1, 0)
    # price_df["sell"] = price_df["sell"].shift(1)
    #
    if from_dt:
        buy_date = pd.Timestamp(from_dt)
    else:
        buy_date = price_df.index[0]
    if to_dt:
        sell_date = pd.Timestamp(to_dt)
    else:
        sell_date = price_df.index[-1]

    price_df_sig = price_df[(price_df.index >= buy_date) & (price_df.index <= sell_date)]

    return price_df_sig

def trading_signal_postprocess(i_agent_action: pd.DataFrame, holding_win_thresh = 5, buy_win_thresh = 3):
    """
    Post-process buy & sell signal based on ad-holc rule. [TODO] optimize params on dev
    buy/sell column: signal (1 or 0). In buy, 1 = buy, 0 = No-op, In Sell, 1 = sell, 0 = no-nop
    """

    agent_action = i_agent_action.copy()
    agent_action['Buy'] = agent_action['Buy'] > 0
    agent_action['Sell'] = agent_action['Sell'] > 0
    
    col_map = dict(map(lambda x: (x, x.title()), agent_action.columns))
    agent_action = agent_action.rename(columns = col_map)

    agent_action = agent_action[["Open", "High", "Low", "Close", "Volume", "Buy", "Sell"]]

    #Post-processing signal
    # holding_win_thresh = 5
    # buy_win_thresh = 3
    buy_sell = agent_action[["Buy", "Sell"]]

    #buy signal
    buy_dt = buy_sell[buy_sell["Buy"]].index
    is_keep = [True] * len(buy_dt)
    for k in range(1, len(buy_dt)):
        msk = (agent_action.index >= buy_dt[k-1]) & (agent_action.index < buy_dt[k])
        # ddist = (buy_dt[k] - buy_dt[k-1]).days
        ddist = agent_action.index[msk].shape[0]
        if ddist < buy_win_thresh:
            is_keep[k] = False        
    buy_signal = buy_dt[is_keep]
    if buy_signal.shape[0] == 0 and buy_dt.shape[0] > 0:
        buy_signal = buy_dt[0]

    #sell signal
    sell_dt = buy_sell[buy_sell["Sell"]].index
    is_keep = [] 
    for k in range(0, len(buy_signal)):
        if k < len(buy_signal) - 1:
            ddt = sell_dt[(sell_dt > buy_signal[k]) & (sell_dt < buy_signal[k+1])]
        else:
            ddt = sell_dt[(sell_dt > buy_signal[k])]
        if ddt.shape[0]:        
            for vv in ddt:
                # print(f"*** {vv}, {buy_signal[k]}")
                msk = (agent_action.index >= buy_signal[k]) & (agent_action.index <= vv)
                if sum(msk) >= holding_win_thresh:
                    is_keep.append(vv)
                    break

    agent_action["Buy_filter"] = agent_action.index.map(lambda x: x in buy_signal)
    agent_action["Sell_filter"] = agent_action.index.map(lambda x: x in is_keep)

    return agent_action

def plot_backtest_metric(symbol, from_dt = None, to_dt = None, backtest_output_dir = None, save_to = None, enable_signal_filter = True, source = "finnhub"):
    """
    from_dt / to_dt: backtest date range,
    """
    def dt(x):
        return x.date()
    
    #get finAgent
    price_df = get_finagent_action(symbol, from_dt, to_dt , backtest_output_dir, source = source)
    # price_df = get_finagent_action(symbol, backtest_output_dir)
    col_map = dict(map(lambda x: (x, x.title()), price_df.columns))
    price_df = price_df.rename(columns = col_map)

    buy_col = "Buy"
    sell_col = "Sell"
    if enable_signal_filter:
        price_df = trading_signal_postprocess(price_df, holding_win_thresh = 5, buy_win_thresh = 3)
        buy_col = "Buy_filter"
        sell_col = "Sell_filter"
                        
    # price_df["buy"] = np.where(price_df[buy_col], 1, np.nan) * 0.98  * price_df['Low']
    # price_df["sell"] = np.where(price_df[sell_col], 1, np.nan) * 1.02  * price_df['High']
    #
    price_df.index = price_df.index.map(lambda x: pytz.timezone('UTC').localize(x))

    stock_price = price_df['Close']
    entries = price_df[buy_col].apply(lambda x: x > 0) 
    exits = price_df[sell_col].apply(lambda x: x > 0) 

    # pf_kwargs = dict(fees = 0.0, direction = 'longonly', init_cash = 10000) #freq='1D', 

    pf = vbt.Portfolio.from_signals(
        stock_price, 
        entries, 
        exits, 
        # pf_kwargs,
        direction = 'longonly', #'both', #
        fees = 0.0,
        init_cash = 10000,
        freq = '1D', 
        # size=30,
    )
    print(pf.total_profit())

    if save_to:
        # parm = {"title": "Hello world"}
        pf.plot(subplots='all').write_image(save_to + ".png", scale = 2.0 )
    else:
        pf.plot(subplots='all').show()

    # price_df.index = price_df.index.to_period("D")
    vx = pf.stats(settings = dict(freq = 'd', risk_free = 0.0)) #[TODO how to set risk_free,]
    print(vx)
    print(pf.positions.records_readable)
    pd.DataFrame(vx).to_csv(save_to + ".csv", sep = "\t", index = True, header = False)

    #report accuracy, F1, AUC..
    perf_results = ml_metric_report(price_df[["Ground_Direction", "Direction"]])
    pd.Series(perf_results).to_csv(save_to + "_acc_f1.csv", sep = "\t", index = True, header = False)


if __name__ == "__main__":
    import yaml

    module_root_pth = Path(os.path.abspath(__file__)).parent.parent.parent
    with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
        log_cfg = yaml.safe_load(fp)
    agent_cfg_path = str(module_root_pth/"config/config.toml")

    rt_pth = Path(log_cfg["finagent_result_root"])
    backtest_out_pth = rt_pth/"backtest_result"
    backtest_out_pth.mkdir(exist_ok=True, parents=True)

    ##
    checkpoint_path = rt_pth/log_cfg["train_checkpoint_path"]
    result_path = rt_pth/log_cfg["train_model_output"]
    log_path = rt_pth/log_cfg["log_path"]
    test_checkpoint_path = rt_pth/log_cfg["test_checkpoint_path"]
    test_results_path = str(rt_pth/log_cfg["test_results_path"])
    llm_model_type = log_cfg["llm_model_type"]
    
    print(f"** Evaluate result from test_results_path = {test_results_path}")

    symbols = log_cfg["symbol"] #["TSLA"] #
    feature_tag = "ta"
    enable_signal_filter = False
    if enable_signal_filter:
        signal_tag = "_filter" #
    else:
        signal_tag = "" #"_filter" #

    # backtest_output_dir = "/home/gs/work/aitrading/traderAgent/data/test_checkpoint"

    for symbol in symbols.split(","):
        symbol = symbol.upper().strip()
        from_dt_train = log_cfg["start_time_train"] #"2024-01-01" #"2024-01-01"
        to_dt_train = log_cfg["end_time_train"]  #"2024-01-20" #"2024-04-30"
        from_dt = log_cfg["start_time_test"] #"2024-05-01" #"2024-05-01"
        to_dt = log_cfg["end_time_test"] #"2024-05-20"
        if True: #plot trading signal
            #signal_src = agent, llm
            saved_file = f"{str(backtest_out_pth)}/{symbol}_{feature_tag}{signal_tag}_{from_dt}_{to_dt}_{llm_model_type}_signal"
            plot_trading_signal(symbol, from_dt_train = from_dt_train, to_dt_train = to_dt_train, from_dt = from_dt, to_dt = to_dt, backtest_output_dir = test_results_path, save_to = saved_file, enable_signal_filter = enable_signal_filter, source=log_cfg["price_source"])       

        if True: #plot trading signal
            saved_file = f"{str(backtest_out_pth)}/{symbol}_{feature_tag}{signal_tag}_{from_dt}_{to_dt}_{llm_model_type}_metric"
            plot_backtest_metric(symbol, from_dt = from_dt, to_dt = to_dt, backtest_output_dir = test_results_path, save_to = saved_file, enable_signal_filter = enable_signal_filter, source=log_cfg["price_source"])               