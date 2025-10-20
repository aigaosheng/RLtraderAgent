import pandas as pd
import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))

from data_pipeline.db_client import SQLClient
from finAgent.market_intelligent.price_mi import fetch_mi_price
from finAgent.market_intelligent.news_mi import fetch_mi_news
from data_pipeline.get_sec import fetch_sec_report, fetch_news_finnhubdb
from datetime import datetime, timedelta
import pytz
from pathlib import Path
# from data_pipeline.finnhub_load import price_fetch
from data_pipeline.sharadar_load import price_fetch

try:
    finnhub_client = SQLClient(os.getenv("USER"), os.getenv("PASS"), os.getenv("FINNHUB_ENDPOINT"), os.getenv("PORT"), 'finnhub')
except:
    finnhub_client = None

from finAgent.tech_signal.price2ti import prepare_prompt
import toml
from pathlib import Path
import os
USE_TECH_IND = False
ta_config_file = str(Path(os.path.abspath(__file__)).parent/"tech_signal/config_ta.toml")
ta_cfg = toml.load(ta_config_file)

def prepare_env_data(symbol, from_dt = "2024-01-01", to_dt = "2024-02-01", source = "finnhub", use_news = True, use_sec = True, use_finnhub_news_mi = False, tb_name = "mkt_intelli_price_v2", model_name = "llama3.1:8b-instruct-q5_K_M", price_mi_window = None):
    # symbol = "QQQ" #"TSLA" #"A"
    # tb_name = "mkt_intelli_price_v2"
    client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
    mi_df = fetch_mi_price(symbol, tb_name = tb_name, model_name = model_name, price_mi_window = price_mi_window, client = client)

    #get historical price
    if from_dt is None:
        from_dt = "1900-01-01" #datetime(1900, 1, 1)
    if to_dt is None:
        to_dt = datetime.now().strftime("%Y-%m-%d")
    
    if source == "yfinance":
        price_df = pd.DataFrame()
        price_df = price_df.ta.ticker(symbol)
    elif source == "finnhub": #dt_to=datetime.fromisoformat(dt_to)
        extra_data = timedelta(days = 60)
        price_df = price_fetch(symbol, timeframe = "D", dt_from = datetime.fromisoformat(from_dt) - extra_data, dt_to = datetime.fromisoformat(to_dt))
        if price_df.index[0].tzinfo.zone != "US/Eastern" and price_df.index[0].tzinfo.zone:
            price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), '%Y-%m-%d')))
    else:
        raise Exception("Data source only support yfinance or finnhub")
    
    price_df['dt'] = price_df.index.map(lambda x: x.date().strftime("%Y-%m-%d"))
    price_df.reset_index(inplace = True)        
    price_df = price_df[["Date", "Close", "Volume", "dt"]].set_index("dt")

    #moment
    # nameb = "moment_{period}d_bwd"
    # namef = "moment_{period}d_fwd"
    # moment_names = []
    # for nday in sorted(momentum_period):
    #     price_df[nameb.format(period = nday)] = price_df["Close"].pct_change(nday) #today/previous
    #     price_df[namef.format(period = nday)] = price_df[nameb.format(period = nday)].shift(-nday) #next day /today
    #     moment_names.append(nameb.format(period = nday))
    #     moment_names.append(namef.format(period = nday))
    
    # print(f"*** Extracted momentum -> {moment_names}")

    msk = (price_df.index >= from_dt) & (price_df.index <= to_dt)
    price_df = price_df[msk]

    data = price_df.join(mi_df, how = "inner")

    col_used = ["Close", "Volume"] # + moment_names
    
    data = data.reset_index()[["Date"] + col_used + ["summary", "query"]] #[["Date", "Close", "summary"]]

    #Fetech news
    # tb_name = "mkt_intelli_news"
    if use_news:
        try:
            if use_finnhub_news_mi:
                mi_news_df = fetch_news_finnhubdb(symbol, from_dt, to_dt) 
                mi_news_df.index = mi_news_df.index.map(lambda x: pytz.timezone('US/Eastern').localize(x))       
            else:
                client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
                mi_news_df = fetch_mi_news(symbol, client = client)
                mi_news_df.index = mi_news_df.index.map(lambda x: x.astimezone(pytz.timezone('US/Eastern')))
        except:
            mi_news_df = None
    else:
        mi_news_df = None
    #Fetech all SEC
    if use_sec:
        try:
            mi_sec_df = fetch_sec_report([symbol])
            mi_sec_df.index = mi_sec_df.index.map(lambda x: x.astimezone(pytz.timezone('US/Eastern')))
        except:
            mi_sec_df = None
    else:
        mi_sec_df = None
    #
    dt_seq = data["Date"]
    env_data = {}
    for pid, vv in data.iterrows():
        #aggregate news
        if mi_news_df is not None and mi_news_df.shape[0] > 0 :
            if pid > 0:
                msk = (mi_news_df.index >= dt_seq[pid - 1]) & (mi_news_df.index < vv["Date"])
            else:
                dd = vv["Date"] - timedelta(days = 1)
                msk = (mi_news_df.index >= dd) & (mi_news_df.index < vv["Date"])
            news_docs = mi_news_df[msk]["summary"].to_list()
        else:
            news_docs = []

        #aggregate SEC
        if mi_sec_df is not None and mi_sec_df.shape[0] > 0:
            if pid > 0:
                msk = (mi_sec_df.index >= dt_seq[pid - 1]) & (mi_sec_df.index < vv["Date"])
            else:
                dd = vv["Date"] - timedelta(days = 365)
                msk = (mi_sec_df.index >= dd) & (mi_sec_df.index < vv["Date"])
            sec_10_K_docs = mi_sec_df[msk & (mi_sec_df["form"] == "10-K")].tail(1)["summary"].to_list()
            sec_10_Q_docs = mi_sec_df[msk & (mi_sec_df["form"] == "10-Q")].tail(1)["summary"].to_list()
        else:
            sec_10_K_docs = []
            sec_10_Q_docs = []
            
        #
        if not use_news:
            news_docs = []
        if not use_sec:
            sec_10_K_docs = []
            sec_10_Q_docs = []

        pval = vv[col_used].to_dict()

        technical_analysis_desc = vv['summary']
        if USE_TECH_IND:
            try:
                prompt_now = prepare_prompt(symbol, vv["Date"].strftime("%Y-%m-%d"), window_len = 365, ta_config = ta_cfg, source_price="yfinance", use_fundamental=False, use_news=False, use_analyst=False, use_chartist_text=False, use_chartist_image=False, use_download_chartist=False)

                # title = "\n\nList of technical indicator signals"
                investment_now = f"Technical indicator signals are given in the following.\n\n{prompt_now['user_prompt']}"
                technical_analysis_desc = f"{technical_analysis_desc}\n\n{investment_now}"
            except:
                pass

        env_data[vv["Date"]] = {
            "price": {f"{symbol}": pval},
            "filing_k": {f"{symbol}": sec_10_K_docs}, #sec_10_K_docs
            "filing_q": {f"{symbol}": sec_10_Q_docs}, #sec_10_Q_docs
            "news": {f"{symbol}": news_docs}, #news_docs
            "technical_analysis": {f"{symbol}": [technical_analysis_desc]},
            "query_mem": {f"{symbol}": [vv["query"]]},
        }
    return env_data

def prepare_env_data_llmsignal(symbol, from_dt = "2024-01-01", to_dt = "2024-02-01", source = "yfinance", use_news = False, use_sec = False, use_finnhub_news_mi = False, tb_name = "technical_analysis_v2"):

    client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")

    #get historical price
    if from_dt is None:
        from_dt = "1900-01-01" #datetime(1900, 1, 1)
    if to_dt is None:
        to_dt = datetime.now().strftime("%Y-%m-%d")

    mi_df = fetech_llm_signal_v2_staging(symbol, tb_name = tb_name, dt_from=from_dt, dt_to = to_dt)
    def prepare_reason(x):
        s = ""
        if x.reason_technical_analysis and len(x.reason_technical_analysis):
            s += f"Technical analysis result: {x.reason_technical_analysis}\n"
        if x.reason_news_sentiment and len(x.reason_news_sentiment):
            s += f"News sentiment analysis result: {x.reason_news_sentiment}\n"
        if x.reason_fundamental and len(x.reason_fundamental):
            s += f"Company fundamental analysis result: {x.reason_fundamental}\n"
        if x.reason_analyst_recommend and len(x.reason_analyst_recommend):
            s += f"Analyst recommendation result: {x.reason_analyst_recommend}\n"

        return s

    mi_df["summary"] = mi_df.apply(prepare_reason, axis=1)
    mi_df["query"] = ""
    
    if source == "yfinance":
        price_df = pd.DataFrame()
        price_df = price_df.ta.ticker(symbol)
    elif source == "finnhub": #dt_to=datetime.fromisoformat(dt_to)
        extra_data = timedelta(days = 60)
        price_df = price_fetch(symbol, timeframe = "D", dt_from = datetime.fromisoformat(from_dt) - extra_data, dt_to = datetime.fromisoformat(to_dt))

        if price_df.index[0].tzinfo.zone != "US/Eastern" and price_df.index[0].tzinfo.zone:
            price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(x.strftime("%Y-%m-%d"), '%Y-%m-%d')))

        # price_df.index = price_df.index.map(lambda x: pytz.timezone("US/Eastern").localize(x))
    else:
        raise Exception("Data source only support yfinance or finnhub")
    
    price_df['dt'] = price_df.index.map(lambda x: x.date().strftime("%Y-%m-%d"))
    price_df.reset_index(inplace = True)        
    price_df = price_df[["Date", "Close", "Volume", "dt"]].set_index("dt")

    #moment
    # nameb = "moment_{period}d_bwd"
    # namef = "moment_{period}d_fwd"
    # moment_names = []
    # for nday in sorted(momentum_period):
    #     price_df[nameb.format(period = nday)] = price_df["Close"].pct_change(nday) #today/previous
    #     price_df[namef.format(period = nday)] = price_df[nameb.format(period = nday)].shift(-nday) #next day /today
    #     moment_names.append(nameb.format(period = nday))
    #     moment_names.append(namef.format(period = nday))
    
    # print(f"*** Extracted momentum -> {moment_names}")

    msk = (price_df.index >= from_dt) & (price_df.index <= to_dt)
    price_df = price_df[msk]

    mi_df.index = mi_df.index.map(lambda x: x.date().strftime("%Y-%m-%d"))

    data = price_df.join(mi_df, how = "left") #use left rather inner to avoid missing data in mi_df
    data = data.ffill() #fill none

    col_used = ["Close", "Volume"] # + moment_names
    
    data = data.reset_index()[["Date"] + col_used + ["summary", "query"]] #[["Date", "Close", "summary"]]

    #Fetech news
    # tb_name = "mkt_intelli_news"
    if use_news:
        try:
            if use_finnhub_news_mi:
                mi_news_df = fetch_news_finnhubdb(symbol, from_dt, to_dt) 
                mi_news_df.index = mi_news_df.index.map(lambda x: pytz.timezone('US/Eastern').localize(x))       
            else:
                client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
                mi_news_df = fetch_mi_news(symbol, client = client)
                mi_news_df.index = mi_news_df.index.map(lambda x: x.astimezone(pytz.timezone('US/Eastern')))
        except:
            mi_news_df = None
    else:
        mi_news_df = None
    #Fetech all SEC
    if use_sec:
        try:
            mi_sec_df = fetch_sec_report([symbol])
            mi_sec_df.index = mi_sec_df.index.map(lambda x: x.astimezone(pytz.timezone('US/Eastern')))
        except:
            mi_sec_df = None
    else:
        mi_sec_df = None
    #
    dt_seq = data["Date"]
    env_data = {}
    for pid, vv in data.iterrows():
        #aggregate news
        if mi_news_df is not None and mi_news_df.shape[0] > 0 :
            if pid > 0:
                msk = (mi_news_df.index >= dt_seq[pid - 1]) & (mi_news_df.index < vv["Date"])
            else:
                dd = vv["Date"] - timedelta(days = 1)
                msk = (mi_news_df.index >= dd) & (mi_news_df.index < vv["Date"])
            news_docs = mi_news_df[msk]["summary"].to_list()
        else:
            news_docs = []

        #aggregate SEC
        if mi_sec_df is not None and mi_sec_df.shape[0] > 0:
            if pid > 0:
                msk = (mi_sec_df.index >= dt_seq[pid - 1]) & (mi_sec_df.index < vv["Date"])
            else:
                dd = vv["Date"] - timedelta(days = 365)
                msk = (mi_sec_df.index >= dd) & (mi_sec_df.index < vv["Date"])
            sec_10_K_docs = mi_sec_df[msk & (mi_sec_df["form"] == "10-K")].tail(1)["summary"].to_list()
            sec_10_Q_docs = mi_sec_df[msk & (mi_sec_df["form"] == "10-Q")].tail(1)["summary"].to_list()
        else:
            sec_10_K_docs = []
            sec_10_Q_docs = []
            
        #
        if not use_news:
            news_docs = []
        if not use_sec:
            sec_10_K_docs = []
            sec_10_Q_docs = []

        pval = vv[col_used].to_dict()
        env_data[vv["Date"]] = {
            "price": {f"{symbol}": pval},
            "filing_k": {f"{symbol}": sec_10_K_docs}, #sec_10_K_docs
            "filing_q": {f"{symbol}": sec_10_Q_docs}, #sec_10_Q_docs
            "news": {f"{symbol}": news_docs}, #news_docs
            "technical_analysis": {f"{symbol}": [vv["summary"]]},
            "query_mem": {f"{symbol}": [vv["query"]]},
        }
    return env_data

def fetech_llm_signal_v2_staging(symbol, tb_name = "technical_analysis_v2", dt_from = None, dt_to = None):
    """
    tb_name: DB table name for LLM fusing TA/Text signal
    Note: datetime MUST be US/Eastern
    """
    if symbol is None or symbol == "":
        symbol_cond = ""
    else:
        if isinstance(symbol, str):
            symbol_cond = f"symbol = '{symbol}' AND"
        else:
            symbol_cond = f"symbol in {tuple(symbol)} AND"
        
    if dt_from:
        dt_from = str(datetime.strptime(dt_from, "%Y-%m-%d"))
        dt_from_cond = f"AND model_input_date >= '{dt_from}'"
    else:
        dt_from_cond = ""
    if dt_to:
        dt_to = str(datetime.strptime(dt_to, "%Y-%m-%d"))
        dt_to_cond = f"AND model_input_date <= '{dt_to}'"
    else:
        dt_to_cond = ""

    sql_str = f"""SELECT * FROM (
        SELECT symbol, reason, reason_technical_analysis, reason_news_sentiment, reason_fundamental, reason_analyst_recommend,
        model_input_date AS dt, signal as action, 
        ROW_NUMBER() OVER(PARTITION BY symbol, model_input_date ORDER BY created_at DESC ) AS rnk       
        FROM {tb_name}
        WHERE {symbol_cond} model_input_date IS NOT NULL
        {dt_from_cond}
        {dt_to_cond}

    ) A 
    WHERE rnk=1
    """
    strat_df = finnhub_client.query_adhoc(sql_str, column_headers = True)
    strat_df = pd.DataFrame(strat_df[0], columns = strat_df[1])
    strat_df['dt'] = strat_df['dt'].apply(lambda x: pytz.timezone("US/Eastern").localize(datetime.strptime(datetime.strftime(x, "%Y-%m-%d"),"%Y-%m-%d"))).drop(columns = ["rnk"])
    # strat_df['dt'] = strat_df['dt'].apply(lambda x: datetime.strptime(x.strftime("%Y-%m-%d"), "%Y-%m-%d"))

    strat_df.set_index('dt', inplace=True)
    if not strat_df.index.is_monotonic_increasing:
        strat_df.sort_index(inplace = True)
    
    
    def act_fc(x):
        if x:
            if "buy" in x.lower():
                return "buy"
            if "sell" in x.lower():
                return "sell"
            return "hold"
        else:
            return "hold"
    strat_df["action"] = strat_df["action"].apply(lambda x: act_fc(x))

    return strat_df
   
if __name__ == "__main__":
    symbols = "AAPL" #"A" #"QQQ" #
    # dd = prepare_env_data(symbols, "2024-01-10", "2024-09-01", source="finnhub", use_news=True, use_sec=True, use_finnhub_news_mi=True)
    # print(dd.head(3))

    # fetech_llm_signal_v2_staging(symbols, tb_name = "technical_analysis_v2", dt_from = "2024-09-01", dt_to = "2024-10-02")

    prepare_env_data_llmsignal(symbols, from_dt = "2024-09-20", to_dt = "2024-10-02", source="yfinance")
    # with open(f"./{symbols}.pkl", "wb") as fp:
    #     pickle.dump(env_data_pkl, fp)
