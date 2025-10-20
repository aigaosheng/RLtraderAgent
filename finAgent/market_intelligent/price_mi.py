import json
import guardrails as gd
from pydantic import BaseModel, Field
import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent.parent))
from chat import ChatOpenAICompatible
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta
import pytz
from data_pipeline.db_client import SQLClient
from json_parse import getjson
from tqdm import tqdm
from market_intelligent.prompt import prompt_template_technical_analysis, prompt_template_technical_analysis_json_instruct, prompt_template_technical_analysis_gc, prompt_template_technical_analysis_output_format_gc
from langchain_community.chat_models import ChatOllama
from data_pipeline.sharadar_load import price_fetch

from openai import OpenAI
from pydantic import BaseModel, Field
from typing import List
import instructor

import logging
logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

from config.consts import ENABLE_ACTION_IN_PRICE_MI
#  ENABLE_ACTION_IN_PRICE_MI = False

class PriceMarketIntelliResponseGr(BaseModel):
    analysis: str = Field( description = "detailed technical analysis at least 100 words")
    summary: str = Field( description = "summary of the most important insights at least 80 words")
    action: str = Field( description = "BUY, HOLD, or SELL")
    query: str = Field( description = "informative sentence in order to retrieve past market insight similar to today's situmation")
    # query: str = Field(description = "informative content in order to retrieve market intelligence result similar to today's situmation")
    
class PriceMarketIntelliResponseGr_3(BaseModel):
    analysis: str = Field(description = "in-depth technical analysis and detailed reasoning")
    summary: str = Field(description = "summary of the most important insights")
    action: str = Field(description = "recommendation action, a value in BUY, HOLD, and SELL")
    query: str = Field(description = "informative content in order to retrieve past market insight similar to today's situmation")

class PriceMarketIntelliResponseGr_v2(BaseModel):
    analysis: str = Field(description = "reasoning: think step by step")
    summary: str = Field(description = "summary of the most important insights: think step by step")
    action: str = Field(description = "recommendation action, a value in BUY, HOLD, and SELL")
    query: str = Field(description = "informative content in order to retrieve past market insight similar to today's situmation")

class PriceSeqAgent:
    def __init__(self, 
                model_name = "llama3.1:8b-instruct-q5_K_M", 
                end_point = "http://localhost:11434", 
                is_instructor = False,
                temperature = 0.1,
                num_ctx = 2048, #4096,
                num_predict = 512,
        ):
        """
        Note: guardrails used for structure output, rather than instructor tool, but kept.
        """
        self.model_name = model_name
        self.end_point = end_point
        self.system_message = "" #"You are a helpful assistant."
        self.is_instructor = is_instructor

        if is_instructor:
            self.llm = instructor.from_openai(
                OpenAI(
                    base_url = f"{self.end_point}/v1",
                    api_key = "ollama",  # required, but unused
                ),
                mode = instructor.Mode.JSON,
            )            
        else:
            # self.llm = ChatOllama(model = model_name, temperature = 0.1)

            self.guardrail_endpoint = ChatOpenAICompatible(
                end_point = end_point,
                model = model_name,
                # system_message = "",
                other_parameters = {
                    "temperature": temperature, 
                    "num_ctx": num_ctx, 
                    "num_predict": num_predict,
                },
            ).guardrail_endpoint()

        logger.info(f"model = {model_name}, endpoint = {end_point}")

    def instruct_call(self, symbol, price_hist: pd.DataFrame):
        # prompt_now = prompt_template_technical_analysis.format(
        prompt_now = prompt_template_technical_analysis_json_instruct.format(
            symbol = symbol,
            price_data = price_hist,
            today = price_hist.index[-1].strftime("%Y-%m-%d"),
            n_lookback_days = price_hist.shape[0],
            fast_ma_win = 20,
            slow_ma_win = 40,
        )

        if self.is_instructor:
            try:
                resp = self.llm.chat.completions.create(
                    model = self.model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt_now,
                        }
                    ],
                    temperature = 0.1,
                    response_model = PriceMarketIntelliResponse,
                )
                output = {
                    "raw": resp.model_dump_json(indent=2),
                    "json": resp.model_dump_json(indent=2),
                }
            except:
                output = {
                    "raw": resp._raw_response.choices[0].message.content,
                    "json": {},
                }
                
        else:
            messages=[
                # {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content":  prompt_now},
            ]

            resp = self.llm.invoke(messages)
            resp_ln = resp.content.split("\n")
            qid = len(resp_ln)
            for k in range(len(resp_ln) - 1, len(resp_ln)//2, -1):
                if "query" in resp_ln[k].lower():
                    qid = k
                    break
            qid_warn = None
            for k in range(len(resp_ln) - 1, len(resp_ln) - 4, -1):
                if "note:" in resp_ln[k].lower() or "not reflect"  in resp_ln[k].lower() :
                    qid_warn = k
                    break
            if qid_warn:
                del resp_ln[qid_warn:]
            output = {
                "raw": "\n".join(resp_ln[:qid]),
                "json": "\n".join(resp_ln[qid:]),
            }
        return output
    
    def __call__(self, symbol, price_hist: pd.DataFrame):
        import litellm
        from guardrails import Guard
        
        cur_prompt = prompt_template_technical_analysis_gc.format(
            symbol = symbol,
            n_lookback_days = price_hist.shape[0],
            price_data = price_hist[["Close"]].iloc[::-1], #reverse index from latest to past
            today = price_hist.index[-1].strftime("%Y-%m-%d"),
        )
        prompt_now = cur_prompt  + prompt_template_technical_analysis_output_format_gc
        guard = Guard.from_pydantic(
            output_class = PriceMarketIntelliResponseGr, 
            prompt = prompt_now
        )
         
        # Call the Guard to wrap the LLM API call
        try:
            validated_response = guard(
                # litellm.completion,
                self.guardrail_endpoint,
                # model = f"ollama/{self.model_name}", #"ollama/phi3.5:3.8b-mini-instruct-fp16", #
                # max_tokens = 512,
                # api_base = self.end_point, #"http://localhost:11434",
                # msg_history = [
                    # {"role": "user", "content": prompt_now}
                # ],
                output_class = PriceMarketIntelliResponseGr, 
                prompt = prompt_now, 
                reask = 1            
            )

            if validated_response.validation_passed:
                output = {
                    "raw": json.dumps(validated_response.validated_output),
                    "json": None,
                    "model": self.model_name,
                }
                logger.info(f"*** JSON output OK (gc) -> {price_hist.index[-1]}")
            else:
                output = {
                    "raw": json.dumps(validated_response.raw_llm_output),
                    "json": None,
                    "model": self.model_name,
                }
                logger.info(f"*** JSON output fail, raw output -> {price_hist.index[-1]}")
        except:
            output = {"raw": None, "json": None, "model": self.model_name}
            logger.info(f"*** Fail, nothing output -> {price_hist.index[-1]}")
        return output    

class BatchProcessor:
    """
    Batch process price sequence and write insight into DB 
    """
    def __init__(self, from_dt: str = None, 
                 to_dt: str = "2024-08-02", 
                 n_trading_day_train = 3, 
                 n_win_day = 90, 
                 model_name = "llama3.1:8b-instruct-q5_K_M", 
                 end_point = "http://localhost:11434", 
                 is_live = False,
                 is_incremental = True,
                 ) -> None:
        """
        to_dt: latest datetime
        n_trading_day_train: number of days to be used in training (trading days). If from_dt is given, actual n_trading_day_train 
           is calculated based on from_dt and to_dt
        n_win_day: number of days in data analysis
        """
        self.from_dt = from_dt
        self.n_win_day = n_win_day
        self.to_dt = to_dt
        self.model_name = model_name
        self.end_point = end_point
        self.n_trading_day_train = n_trading_day_train
        self.is_incremental = is_incremental
        self.is_live = is_live

        self.agent_mi = PriceSeqAgent(model_name = model_name, end_point = end_point, is_instructor=False)
        try:
            self.client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
        except Exception as e:
            self.client = None
            print(f"{e}")

    def __call__(self, symbol: str, df_all:pd.DataFrame = None, tb_name = None):
        # def mm(x):
        #     return x.date()

        if not isinstance(df_all, pd.DataFrame):
            if True:
                df_all = price_fetch(symbol)
                df_all.index = df_all.index.map(lambda x: x.date())
                dt1 = datetime.strptime(self.to_dt, "%Y-%m-%d").date()
                msk = df_all.index <= dt1
                df_all = df_all[msk]
            else:
                df_all = pd.DataFrame()
                df_all = df_all.ta.ticker(symbol)
                # df = df.tail(200)[["Close", "Volume"]] #"Open", "High", "Low", 
                df_all.index = df_all.index.map(lambda x: x.date())
                col_map = dict(map(lambda x: (x, x.title()), df_all.columns))
                df_all.rename(columns = col_map, inplace = True)
                df_all = df_all[["Open", "High", "Low", "Close", "Volume"]]

                # dt0 = datetime.strptime(self.from_dt, "%Y-%m-%d").date()
                dt1 = datetime.strptime(self.to_dt, "%Y-%m-%d").date()

                msk = df_all.index <= dt1
                df_all = df_all[msk][["Open", "High", "Low", "Close", "Volume"]]
        else:
            col_map = dict(map(lambda x: (x, x.title()), df_all.columns))
            df_all.rename(columns = col_map, inplace = True)
            df_all = df_all[["Open", "High", "Low", "Close", "Volume"]]

        if self.from_dt is not None:
            #check DB to get latest dt
            if self.is_incremental:
                max_dt = fetch_mi_price_maxdt(symbol, tb_name = tb_name, model_name = self.model_name, client = self.client)
                if max_dt:
                    max_dt = (datetime.fromisoformat(max_dt) + timedelta(days = 1)).strftime("%Y-%m-%d")
                    self.from_dt = max_dt

            dt0 = datetime.strptime(self.from_dt, "%Y-%m-%d").date()
            msk = df_all.index >= dt0
            self.n_trading_day_train = msk.sum()
        else:
            assert self.n_win_day > 0, f"from_dt or n_win_day MUST be set one"


        def batch_job(df):
            if self.n_trading_day_train == 0:
                return 
            dt_seq = df.index.to_list()
            dt_train = dt_seq[-self.n_trading_day_train:]

            for nn in tqdm(range(len(dt_train))):
                dt0 = dt_seq[-self.n_trading_day_train + nn - self.n_win_day ]
                dt1 = dt_seq[-self.n_trading_day_train + nn]
                
                resp = self.agent_mi(symbol, df[dt0:dt1])
                # resp_stack.append(resp)
                resp_stack = [resp]

                resp_stack = pd.DataFrame(resp_stack)
                cols = resp_stack.columns.to_list()
                resp_stack['symbol'] = symbol
                cols_ord = ["symbol"] + cols
                resp_stack["dt"] = dt1
                cols_ord += ["dt"]
                resp_stack["created_at"] = pytz.timezone("UTC").localize(datetime.now())
                cols_ord += ["created_at"]
                resp_stack = resp_stack[cols_ord]
                cols_ord += ["price_mi_window"]
                resp_stack["price_mi_window"] = str(self.n_win_day)
                #
                if (tb_name is not None) and (self.client is not None):
                    try:
                        self.client.create_table(resp_stack, tb_name)
                    except Exception as e:
                        print(f"Warning: create table -> {tb_name} -> {e}")

                    try:
                        self.client.update_db(resp_stack, tb_name)
                    except Exception as e:
                        print(f"Warning: write table -> {tb_name} -> {e}")
 
            return True
        
        created_at = pytz.timezone("UTC").localize(datetime.now())
        resp_stack = batch_job(df_all)

def fetch_mi_price(symbol: str, tb_name = "mkt_intelli_price_v2", model_name = "llama3.1:8b-instruct-q5_K_M", price_mi_window = None, client = None, ):
    def parse_raw(x):
        try:
            x1 = json.loads(x)
            sm = f"{x1['analysis']}\n"
            sm += f"{x1['summary']}\n\n"

            # sm = f"Analysis:\n{x1['analysis']}\n"
            # sm += f"Summary:\n{x1['summary']}\n\n"
            
            if ENABLE_ACTION_IN_PRICE_MI:
                sm += f"LLM agent recommends action is {x1['action']} after analyzing historical asset price.\n"
            return sm, x1["query"]
        except:
            return x, x

    if client is None:
        client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
    
    if model_name:
        model_cond = f"AND model = '{model_name}'"
    else:
        model_cond = ""

    if price_mi_window:
        price_mi_cond = f"AND price_mi_window = '{price_mi_window}'"
    else:
        price_mi_cond = ""
        
    q_sql = f"""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, dt ORDER BY created_at DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol = '{symbol}' AND LENGTH(raw) > 0
        {model_cond}
        {price_mi_cond}
    ) A
    WHERE  rnk = 1
    """
    qdata = client.query_adhoc(q_sql, column_headers = True)
    qdf = pd.DataFrame(qdata[0], columns = qdata[1])
    qdf.set_index("dt", inplace = True)
    qdf["parsed_output"] = qdf["raw"].apply(parse_raw)
    qdf["summary"] = qdf["parsed_output"].apply(lambda x: x[0])
    qdf["query"] = qdf["parsed_output"].apply(lambda x: x[1])

    ret_cols = ["symbol", "summary", "query"]

    logger.info(f"** Fetch price analysis result: {symbol}, (table = {tb_name}, model = {model_name})")
    return qdf[ret_cols]

def fetch_mi_price_maxdt(symbol: str, tb_name = "mkt_intelli_price_v2", model_name = "llama3.1:8b-instruct-q5_K_M", price_mi_window = None, client = None):
    if client is None:
        client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")

    if model_name:
        model_cond = f"AND model = '{model_name}'"
    else:
        model_cond = ""

    if price_mi_window:
        price_mi_cond = f"AND price_mi_window = '{price_mi_window}'"
    else:
        price_mi_cond = ""

    q_sql = f"""
    SELECT MAX(dt) FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, dt ORDER BY created_at DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol = '{symbol}'
        {model_cond}
        {price_mi_cond}
    ) A
    WHERE  rnk = 1
    """
    qdata = client.query_adhoc(q_sql, column_headers = True)
    qdf = pd.DataFrame(qdata[0], columns = qdata[1])

    logger.info(f"** Latest date of price analysis results: {qdf['max'].iloc[0]}, {symbol}, (table = {tb_name}, model = {model_name})")

    return qdf["max"].iloc[0]


def onlineUpdatePriceMi(symbol, from_dt, to_dt, is_incremental = True):
    import yaml

    module_root_pth = Path(os.path.abspath(__file__)).parent.parent.parent
    with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
        log_cfg = yaml.safe_load(fp)

    # from_dt = log_cfg["start_time_train"] #"2023-01-01"#"2024-08-23" #"2024-01-01"
    # to_dt = log_cfg["end_time_test"] #"2024-09-06" #"2023-12-31" #

    model_name = "llama3.1:8b-instruct-q5_K_M" # "llama3.2:3b-instruct-fp16" #" 
    end_point = "http://localhost:11434"
    price_mi_window = 59 #39 #19 # 

    inst_process = BatchProcessor(from_dt = from_dt, #"2024-01-01", 
                                    to_dt = to_dt, 
                                    n_trading_day_train = None, 
                                    n_win_day = price_mi_window, 
                                    model_name = model_name, #"llama3.1:8b-instruct-fp16", #"llama3.1:8b-instruct-q5_K_M", 
                                    end_point = end_point, #"http://localhost:11434", #default Llama3.1-8b
                                    is_live=False, 
                                    is_incremental = is_incremental)
    
    inst_process(symbol, df_all = None, tb_name = "mkt_intelli_price_v2")

if __name__ == "__main__":
    import yaml

    module_root_pth = Path(os.path.abspath(__file__)).parent.parent.parent
    with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
        log_cfg = yaml.safe_load(fp)

    from_dt = log_cfg["start_time_train"] #"2023-01-01"#"2024-08-23" #"2024-01-01"
    to_dt = log_cfg["end_time_test"] #"2024-09-06" #"2023-12-31" #

    model_name = "llama3.1:8b-instruct-q5_K_M" # "llama3.2:3b-instruct-fp16" #" 
    end_point = "http://localhost:11434"
    price_mi_window = 59 #39 #19 # 

    for symbol in log_cfg["symbol"].split(","):
        # symbol = "TSLA"

    # for symbol in [ "SQQQ", "A", "MSFT", "AAPL", "GOOG", "AMZN", "BABA"]: #["QQQ", ]:#,  "AAPL"]: "NVDA", "TSLA",]:#
        # client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
        inst_process = BatchProcessor(from_dt = from_dt, #"2024-01-01", 
                                      to_dt = to_dt, 
                                      n_trading_day_train = None, 
                                      n_win_day = price_mi_window, 
                                      model_name = model_name, #"llama3.1:8b-instruct-fp16", #"llama3.1:8b-instruct-q5_K_M", 
                                      end_point = end_point, #"http://localhost:11434", #default Llama3.1-8b
                                      is_live=False, 
                                      is_incremental = False
                                      )
        
        inst_process(symbol, df_all = None, tb_name = "mkt_intelli_price_v2")

# if __name__ == "__main1__":
#     tb_name = "mkt_intelli_price"

#     client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")

#     symbol = "QQQ" #"A"
#     data = fetch_mi_price(symbol, client = client)

#     print(data)


#     q_sql = f"""
# SELECT * FROM (
#     SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, dt ORDER BY created_at DESC ) AS rnk
#     FROM {tb_name}
#     WHERE symbol = '{symbol}'
# ) A
# WHERE  rnk = 1
#     """
#     dd = client.query_adhoc(q_sql, column_headers = True)
#     dff = pd.DataFrame(dd[0], columns = dd[1])
#     print(dff)

