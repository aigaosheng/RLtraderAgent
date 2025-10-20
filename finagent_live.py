import os
import toml
import typer
import logging
import pickle
import warnings
from tqdm import tqdm
from dotenv import load_dotenv
from datetime import datetime, timedelta
from typing import Union
from finAgent import MarketEnvironment, LLMAgent, RunMode
from finAgent.prepare_env_data import prepare_env_data, prepare_env_data_llmsignal
import pytz
from pathlib import Path
import time
import copy
from data_pipeline.get_company_profile import fetch_company_profile
from finAgent.environment import envDataRecord
from finAgent.market_intelligent.price_mi import onlineUpdatePriceMi
from collections import OrderedDict
import shutil
import math
import yaml
import argparse

from config.consts import TRAIN_SIGNAL_LOOKFOWARD_DAY, MOMENTUM_CHOICES, USE_LLM_SIGNAL

class env_data_mem:
    def __init__(self, max_mem_size = 20):
        self.max_mem_size = max_mem_size
        self.data_stack = []
    
    def add(self, sample: envDataRecord, lookback_days = [1, 3]):
        if len(self.data_stack) >= self.max_mem_size:
            self.data_stack.pop(0)

        sample_wmom = self.get_momentum(sample, lookback_days)

        self.data_stack.append(sample_wmom)
    
    def get_momentum(self, cur_env, lookback_days = [1, 3]):
        prefix = "moment_{n}d_bwd"
        m = {}
        for nday in lookback_days:
            if nday > len(self.data_stack):
                # print(f"*** overflow. Lookback_days MUST be less than {len(self.data_stack)}")
                m[prefix.format(n = nday)] = None
                continue
            
            past_env = self.data_stack[-nday]

            m[prefix.format(n = nday)] = cur_env.cur_price["Close"] / past_env.cur_price["Close"] - 1.0
        cur_env.cur_price.update(m)
        # cur_env.cur_record = m.get(prefix.format(n = TRAIN_SIGNAL_LOOKFOWARD_DAY), 0.0) 
        cur_env.cur_record = None #Set dynamically
        # #update cur_record, i.e. 1d momentum

        return cur_env
    
    def get_env_ydy(self,):
        return self.data_stack[-2]
    
    def get_env_tdy(self,):
        return self.data_stack[-1]

    def get_env_lookback(self, nday):
        return self.data_stack[-(nday + 1)]
    
    @staticmethod
    def get_cur_record(cur_env, n_lookfwd_day):
        prefix = "moment_{n}d_bwd"
        cur_record = cur_env.cur_price.get(prefix.format(n = n_lookfwd_day), None) 

        return cur_record


# set up
# load_dotenv()
def trader_agent(
            symbols: str = "AAPL,GOOG", #ticker str sep by comma
             start_time: str = "2024-05-01",
             end_time: str = "2024-07-05",
             start_time_test: str = "",
             config_path: str = "./config/config.toml", #agent configure
             checkpoint_path_train: str = "train_checkpoint", #In train: path to save trained model, In test: load model
             model_output_log: str = None,  #path to save logging file
             use_news: bool = True,
             use_sec: bool = True,
             use_finnhub_news_mi = True,
             source: str = "finnhub",
             llm_model_type: str = "llama3_1_70b",
             is_reset = True, #True: reset agent model, False: continuos learn and predict
             live_predict = False, #live predict, process 1 day data, simulate live trading prediction
) -> None:
    """
    Note: currently ONLY 1 symbol supported
    """
    #get ticker. Only support 1 now. Multi-symbols [TODO]
    symbol = list(map(lambda x: x.strip(), symbols.split(",")))[0]
    # symbols = list(map(lambda x: x.strip(), symbols.split(",")))

    #setup logger
    # set up logging
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logging_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.handlers.clear()
    file_handler = logging.FileHandler(
        os.path.join(
            model_output_log,
            f'{symbol}_run.log',
        ),
        mode="a",
    )
    file_handler.setFormatter(logging_formatter)
    logger.addHandler(file_handler)

    #load configure file
    config_raw = toml.load(config_path)
    config = copy.deepcopy(config_raw)

    try:
        company_info = fetch_company_profile(symbol)
        company_info = dict(company_info.iloc[0])
    except:
        company_info = {}
 
    # load config and update for particular ticker    
    assert llm_model_type in ("llama3_1_70b", "llama3_1_8b", "openai"), f"** Warning: llm_model_type must be llama3_1_70b, llama3_1_8b"

    config["chat"]["model"] = config["llm"][llm_model_type]["model"] if config["llm"][llm_model_type].get("model", None) else config["chat"]["model"]
    config["chat"]["end_point"] = config["llm"][llm_model_type]["end_point"] if config["llm"][llm_model_type].get("end_point", None) else config["chat"]["end_point"]

    emb_cfg = config["agent"]["agent_1"]["embedding"]["detail"]
    emb_cfg["embedding_model"] = config["llm"][llm_model_type]["embedding_model"] if config["llm"][llm_model_type].get("embedding_model", None) else emb_cfg["embedding_model"]
    emb_cfg["base_url"] = config["llm"][llm_model_type]["end_point"] if config["llm"][llm_model_type].get("end_point", None) else emb_cfg["base_url"]


    config["general"]["agent_name"] = config["general"]["agent_name"].format(symbol = symbol)
    config["general"]["trading_symbol"] = config["general"]["trading_symbol"].format(symbol = symbol)
    config["general"]["character_string"] = config["general"]["system_prompt_high_level"].format(symbol = symbol)

    #fetech env data from DB
    tb_name = config["database"]["price_mi"]["tb_name"]
    model_name = config["database"]["price_mi"]["model_name"] if config["database"]["price_mi"]["model_name"] else None #"llama3.1:8b-instruct-fp16" #"llama3.1:8b-instruct-q5_K_M"
    price_mi_window = config["database"]["price_mi"]["price_mi_window"] if config["database"]["price_mi"]["price_mi_window"] else None 

    #
    memory_query_source = config["general"]["memory_query_source"]
    assert memory_query_source in ("technical_analysis", "technical_analysis_query", None), f"memory query source must be technical_analysis, technical_analysis_query, None"

    #Step 1: Update Market price intelligence summary incrementally
    if live_predict:
        onlineUpdatePriceMi(symbol, start_time_test, end_time, is_incremental = True)

    if live_predict:
        is_reset = False

    #Step 2: stack to keep the ordered (date) env data list, preload n-day history data to precompute past moment & return 
    # used in current day prediction
    max_stack_size = max(MOMENTUM_CHOICES) + 1
    env_stack = env_data_mem(max_mem_size = max_stack_size) #keep data

    #warm-up to aggregate data up to max_momentum lookback + 1
    warmup_days = max(MOMENTUM_CHOICES) + 3
    #update start-time
    dt_from_min = (datetime.strptime(start_time_test, "%Y-%m-%d") - timedelta(days = math.ceil(warmup_days/5) * 7)).strftime("%Y-%m-%d")
    if live_predict:
        start_time = dt_from_min
    else:
        #Check minimal train history required
        if start_time > dt_from_min:
            logger.info(f"** start-train time updated : {start_time} -> {dt_from_min}")
            start_time = dt_from_min

    #
    if USE_LLM_SIGNAL:
        env_data_pkl = prepare_env_data_llmsignal(symbols, from_dt = start_time, to_dt = end_time, source = source)
    else:
        env_data_pkl = prepare_env_data(symbol, from_dt = start_time, to_dt = end_time, source = source, use_news = use_news, use_sec = use_sec, use_finnhub_news_mi = use_finnhub_news_mi, tb_name = tb_name, model_name = model_name, price_mi_window=price_mi_window) #config["chat"]["model"])

    # if not is_reset:
    #     env_data_pkl_filter = OrderedDict(list(env_data_pkl.items())[-(warmup_days+1):])
    #     env_data_pkl = env_data_pkl_filter
        
    #
    environment = MarketEnvironment(
        symbol = config["general"]["trading_symbol"],
        env_data_pkl = env_data_pkl,
        start_date = pytz.timezone('US/Eastern').localize(datetime.strptime(start_time, "%Y-%m-%d")), #.date(),
        end_date = pytz.timezone('US/Eastern').localize(datetime.strptime(end_time, "%Y-%m-%d")), #.date(),
    )
    start_time_test = pytz.timezone('US/Eastern').localize(datetime.strptime(start_time_test, "%Y-%m-%d"))

    if is_reset:
        config["logger_file"] = logger
        agent_model_pth = os.path.join(checkpoint_path_train, f"agent_{symbol}")
        Path(agent_model_pth).mkdir(parents=True, exist_ok=True)
        the_agent = LLMAgent.from_config(config)
    else:
        try:
            trained_agent_model_pth = os.path.join(checkpoint_path_train, f"agent_{symbol}")
            the_agent = LLMAgent.load_checkpoint(path = trained_agent_model_pth)  # type: ignore
            # the_agent.counter = 0
            # the_agent.portfolio.reset()
            #
            agent_model_pth = os.path.join(checkpoint_path_train, f"agent_{symbol}")
            # Path(agent_model_pth).mkdir(parents=True, exist_ok=True)
        except:
            config["logger_file"] = logger
            agent_model_pth = os.path.join(checkpoint_path_train, f"agent_{symbol}")
            Path(agent_model_pth).mkdir(parents=True, exist_ok=True)
            the_agent = LLMAgent.from_config(config)

    # start simulation
    pbar = tqdm(total = environment.simulation_length)
    market_info_pre = None


    # for _ in range(warmup_days):
    #     market_info_now = environment.step(run_mode = None)
    #     env_stack.add(market_info_now, lookback_days = MOMENTUM_CHOICES)
    #     the_agent.counter += 1
    # if not is_reset:
    if is_reset or live_predict:
        the_agent.counter = 0

    while True:
        logger.info(f"Step {the_agent.counter}")
        the_agent.counter += 1

        #now is today's close, train agent based on yesterday (reward is known). Predict for next day.
        market_info_now = environment.step(run_mode = None)
        if market_info_now.cur_date is None:
            break
        
        if the_agent.counter <= warmup_days or (market_info_now.cur_date < start_time_test and live_predict):
            env_stack.add(market_info_now, lookback_days = MOMENTUM_CHOICES)
            logger.info(f"** Warm up {market_info_now.cur_date}")
            pbar.update(1)
            continue

        #Add env data into stack and calculate momentum
        env_stack.add(market_info_now, lookback_days = MOMENTUM_CHOICES)
        #
        market_info_now = env_stack.get_env_tdy()
        market_info_pre = env_stack.get_env_lookback(nday = TRAIN_SIGNAL_LOOKFOWARD_DAY)


        if market_info_pre is None:
            market_info_pre = copy.deepcopy(market_info_now)
            pbar.update(1)
            continue

        def one_step_train(run_mode_var):
            if run_mode_var == RunMode.Train:
                #use previous day to train agent because future 
                market_info = copy.deepcopy(market_info_pre)
                market_info.cur_record = env_data_mem.get_cur_record(market_info_now, TRAIN_SIGNAL_LOOKFOWARD_DAY)
                assert isinstance(market_info.cur_record, float), f"** cur_record ERROR"
            else:
                market_info = copy.deepcopy(market_info_now)
                market_info.cur_record = None

            logger.info(f"Date {market_info.cur_date}")
            logger.info(f"Record {market_info.cur_record}")
            if market_info.finished:  # if done break
                # save checkpoint every time, openai api is not stable
                the_agent.save_checkpoint(path = agent_model_pth, force = True)
                environment.save_checkpoint(path = agent_model_pth, force = True)
                return False

            the_agent.step(
                market_info = market_info, 
                run_mode = run_mode_var,
                query_source = memory_query_source, #"technical_analysis_query", #"technical_analysis",#
            )  # type: ignore

            return True
        
        if market_info_now.cur_date >= start_time_test:
            run_mode_var = RunMode.Test
            if not one_step_train(RunMode.Train):
                break
            if not one_step_train(RunMode.Test):
                break
        else:
            run_mode_var = RunMode.Train
            if not one_step_train(RunMode.Train):
                break

        pbar.update(1)
        # save checkpoint every time, openai api is not stable
        the_agent.save_checkpoint(path = agent_model_pth, force = True)
        environment.save_checkpoint(path = agent_model_pth, force = True)

        #
        market_info_pre = copy.deepcopy(market_info_now)

    if live_predict:
        latest_action = the_agent.portfolio.get_action_df().tail(5)
        logger.info(f"*** Predict Signal for {symbol} ***\n{latest_action}\n******")

if __name__ == "__main__":
#python finagent_live.py --model FinAgent_result/1105-r5 --train False --start 2024-11-04 --end 2024-11-04 --symbols QQQ
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help = "Trained agent model root path, e.g. root/train_checkpoint/agent_ticker")
    parser.add_argument("--train", type = str, help = "true = train model, false = predict signal based on trained model")
    parser.add_argument("--start", type=str, help = "start time to predict (inclusive)")
    parser.add_argument("--end", type=str, help = "end time to predict (inclusive)")
    parser.add_argument("--symbols", type=str, help = "symbol, e.g. QQQ, or symbol list, e.g. 'AAPL,QQQ'")

    # Read arguments from command line
    args = parser.parse_args()
    print(args)

    if isinstance(args.model, str) and Path(args.model).exists():
        checkpoint_path_root = Path(args.model)
        print(f"** checkpoint_path_root -> {checkpoint_path_root}")
    else:
        raise Exception(f"** path not exist -> {args.model}")
    print(type(args.train))

    live_predict = False if args.train.lower() == 'true' else True
    reset_agent = True if args.train.lower() == 'true' else False
    print(f"live_predict -> {live_predict}")
    print(f"reset_agent -> {reset_agent}")

    try:
        datetime.strptime(args.start, "%Y-%m-%d")
        start_tm = args.start
        print(f"** start -> {start_tm}")
    except Exception as e:
        print(f"** start format must be yyyy-mm-dd, e.g. 2024-01-01")
    try:
        datetime.strptime(args.start, "%Y-%m-%d")
        end_tm = args.end
        print(f"** end -> {end_tm}")
    except Exception as e:
        print(f"** start format must be yyyy-mm-dd, e.g. 2024-01-01")
    
    symbol_list = list(map(lambda x: x.upper(), args.symbols.split(",")))
    # symbol_list = log_cfg["symbol"].split(",")
    print(f"** symbol_list -> {symbol_list}")

    module_root_pth = Path(os.path.abspath(__file__)).parent
    with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
        log_cfg = yaml.safe_load(fp)
    agent_cfg_path = str(module_root_pth/"config/config.toml")

    # rt_pth = Path(log_cfg["finagent_result_root"])
    rt_pth = Path(checkpoint_path_root)
    checkpoint_path_train = rt_pth/log_cfg["train_checkpoint_path"]
    log_path = rt_pth/log_cfg["log_path"]

    checkpoint_path_train.mkdir(parents = True, exist_ok=True)
    log_path.mkdir(parents = True, exist_ok=True)
    
    # *** Live predict to copy model into another fold
    if live_predict: #log_cfg["live_predict"]:
        live_predict_path = Path(str(checkpoint_path_train.parent) + "_live")/checkpoint_path_train.name
        live_predict_path.mkdir(parents = True, exist_ok = True)

        if not live_predict_path.exists():
            model_pth_pred = shutil.copytree(checkpoint_path_train, live_predict_path, dirs_exist_ok = False)
            print(f"** Copy trained model : {checkpoint_path_train} -> {model_pth_pred}")
            checkpoint_path_train = live_predict_path
        else:
            checkpoint_path_train = live_predict_path

    if live_predict:
        start_dt_train = ""
        start_dt_test = start_tm
        end_dt_test = end_tm
    else:
        start_dt_train = log_cfg["start_time_train"]
        # end_dt_train = log_cfg["end_time_train"]
        start_dt_test = log_cfg["start_time_test"]
        end_dt_test = log_cfg["end_time_test"]

    for symbol in symbol_list:
        print(f"**** Processing {symbol}")

        params = {
            "symbols": symbol, #log_cfg["symbol"],
            "start_time": start_dt_train, #start_time of train untill start_time_test ,
            "end_time": end_dt_test,
            "start_time_test": start_dt_test, #start time of predict
            # "run_mode": "train",
            "config_path": agent_cfg_path, #str(rt_pth/"config/config.toml"), #"./config/config.toml",
            "model_output_log": log_path,
            "checkpoint_path_train": str(checkpoint_path_train),
            # "result_path": str(test_results_path),
            "use_news": log_cfg["use_news"], #True,
            "use_sec": log_cfg["use_sec"], #True,
            "use_finnhub_news_mi": log_cfg["use_finnhub_news_mi"], #False,
            "source": log_cfg["price_source"],
            "llm_model_type": log_cfg["llm_model_type"],
            "is_reset": reset_agent, #True, #True, #True: reset agent
            "live_predict": live_predict, #log_cfg["live_predict"], #only proce 1 time stampt one call
        }
        trader_agent(
            **params
        )
