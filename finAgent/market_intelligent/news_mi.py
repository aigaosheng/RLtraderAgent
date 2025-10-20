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
from market_intelligent.prompt import news_prompt_tmpl
from langchain_community.chat_models import ChatOllama
from data_pipeline.get_news import fetch_news_benzinga

class TextAgent:
    def __init__(self, model_name = "llama3.1:8b-instruct-q5_K_M", end_point = "http://localhost:11434/api/generate"):
        self.model_name = model_name
        self.end_point = end_point
        self.system_message = "" #"You are a helpful assistant."

        self.llm = ChatOllama(model = model_name, temperature = 0.1)

    def __call__(self, symbol, text: str, date_now: str):
        prompt_now = news_prompt_tmpl.format(
            symbol = symbol,
            news_article = text,
            today = date_now,
        )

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

class BatchProcessor:
    """
    Batch process price sequence and write insight into DB 
    """
    def __init__(self, model_name = "llama3.1:8b-instruct-q5_K_M", end_point = "http://localhost:11434/api/generate", is_live = False) -> None:
        """
        """
        self.model_name = model_name
        self.end_point = end_point

        self.agent_mi = TextAgent(model_name = model_name, end_point = end_point)
        try:
            self.client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
        except Exception as e:
            self.client = None
            print(f"{e}")

    def __call__(self, symbol: str, text_list, tb_name = None):
        for _, doc in tqdm(text_list.iterrows()):
            #dt_now is US/EAST, to align with US market price
            dt_now = doc["Date_east"].date()            
            resp = self.agent_mi(symbol, doc["text_clean"], date_now = dt_now)
            resp = {
                "raw": resp["raw"],
                "query": resp["json"],
            }
            resp_stack = [resp]

            resp_stack = pd.DataFrame(resp_stack)
            cols = resp_stack.columns.to_list()
            resp_stack['symbol'] = symbol
            cols_ord = ["symbol"] + cols
            resp_stack["publish_at"] = doc["Date_utc"] 
            cols_ord += ["publish_at"]
            resp_stack["created_at"] = pytz.timezone("UTC").localize(datetime.now())
            cols_ord += ["created_at"]
            resp_stack = resp_stack[cols_ord]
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
            # break

def fetch_mi_news(symbol: str, tb_name = "mkt_intelli_news", client = None):
    client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")

    q_sql = f"""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, publish_at ORDER BY created_at DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol = '{symbol}'
    ) A
    WHERE  rnk = 1
    """
    qdata = client.query_adhoc(q_sql, column_headers = True)
    qdf = pd.DataFrame(qdata[0], columns = qdata[1])
    qdf.set_index("publish_at", inplace = True)

    return qdf

def fetch_mi_news_finnhub(symbol: str, tb_name = "coy_news", client = None):
    client = SQLClient('postgres', 'gs', "localhost", "5432", "finnhub")

    q_sql = f"""
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER(PARTITION BY symbol, publish_at ORDER BY created_at DESC ) AS rnk
        FROM {tb_name}
        WHERE symbol = '{symbol}'
    ) A
    WHERE  rnk = 1
    """
    qdata = client.query_adhoc(q_sql, column_headers = True)
    qdf = pd.DataFrame(qdata[0], columns = qdata[1])
    qdf.set_index("publish_at", inplace = True)

    return qdf

if __name__ == "__main__":
    from_dt = "2024-01-01"
    to_dt = "2024-08-08"
    dtarg = list(map(lambda x: int(x), from_dt.split("-")))
    dt1 = datetime(*dtarg, 0, 0, 0)
    dtarg = list(map(lambda x: int(x), to_dt.split("-")))
    dt2 = datetime(*dtarg, 23, 59, 59)

    for symbol in ["AAPL"]: #["A", "AAPL", "GOOG", "AMZN", "BABA"]:
        # client = SQLClient('postgres', 'gs', "localhost", "5432", "stock")
        news_list = fetch_news_benzinga([symbol], dt1, dt2)
        inst_process = BatchProcessor()
        inst_process(symbol, news_list, tb_name = "mkt_intelli_news")

