import os
import shutil
import pickle
from datetime import date, datetime
from typing import List, Dict, Tuple, Union, Any
from pydantic import BaseModel, ValidationError
import pandas as pd
from finAgent.run_type import RunMode

# type alias
market_info_type = Tuple[
    date,  # cur date
    float,  # cur price
    Union[str, None],  # cur filing_k
    Union[str, None],  # cur filing_q
    List[str],  # cur news
    Union[str, None],  # cur price analysis report
    float,  # cur record
    bool,  # termination flag
]
terminated_market_info_type = Tuple[None, None, None, None, None, None, bool]


# env data structure validation
class OneDateRecord(BaseModel):
    price: Dict[str, dict]
    filing_k: Dict[str, List[str]]
    filing_q: Dict[str, List[str]]
    news: Dict[str, List[str]] #ta_summary: Dict[str, str], [TODO]
    technical_analysis: Dict[str, List[str]]

class envDataRecord(BaseModel):
    cur_date: datetime = None
    cur_price: Dict[str, Any] = None
    cur_filing_k: List[str] = None
    cur_filing_q: List[str] = None
    cur_news: List[str] = None
    cur_technical_analysis: List[str] = None
    cur_record: Union[float, None] = None #lookback moment
    cur_query: List[str] = None
    finished: bool = True

class MarketEnvironment:
    def __init__(
        self,
        env_data_pkl: Dict[date, Dict[str, Any]],
        start_date: date,
        end_date: date,
        symbol: str,
    ) -> None:
        # validate structure
        first_date = list(env_data_pkl.keys())[0]
        if not isinstance(first_date, date):
            raise TypeError("env_data_pkl keys must be date type")
        try:
            OneDateRecord.model_validate(env_data_pkl[first_date])
        except ValidationError as e:
            raise e 
        self.date_series = pd.DataFrame(env_data_pkl.keys(), columns = ['Date'])
        
        print(f'** Price data point: total = {len(self.date_series)}, ({self.date_series["Date"].min()} - {self.date_series["Date"].max()})')
        self.date_series = self.date_series[(self.date_series["Date"] >= start_date) & (self.date_series["Date"] <= end_date)].sort_values(by = "Date", ascending = True)
        if self.date_series.shape[0] == 0:
            raise ValueError(f"No data beteween start_date = {start_date} and end_date = {end_date}. Validate date in input price data")
        self.start_date = self.date_series["Date"].min()
        self.end_date = self.date_series["Date"].max()
        self.simulation_length = self.date_series.shape[0] - 1
        self.date_series = self.date_series["Date"].to_list()
        self.date_series_keep = self.date_series.copy()
        self.cur_date = None
        self.env_data = env_data_pkl
        self.symbol = symbol

    def reset(self) -> None:
        self.date_series = [
            i
            for i in self.date_series_keep
            if (i >= self.start_date) and (i <= self.end_date)
        ]
        self.date_series = sorted(self.date_series)
        self.cur_date = None

    def step(self, run_mode: RunMode) -> envDataRecord:
        try:
            self.cur_date = self.date_series.pop(0)  # type: ignore
            # future_date = self.date_series[0] if run_mode == RunMode.Train else None # type: ignore
        except IndexError:
            return envDataRecord()

        cur_date = self.cur_date
        cur_price = self.env_data[self.cur_date]["price"]
        # if future_date:
        #     future_price = self.env_data[future_date]["price"]
        # else:
        #     future_price = None
        
        cur_filing_k = self.env_data[self.cur_date]["filing_k"]
        cur_filing_q = self.env_data[self.cur_date]["filing_q"]
        cur_news = self.env_data[self.cur_date]["news"]
        cur_technical_analysis = self.env_data[self.cur_date]["technical_analysis"]

        cur_record = { ##TODO: NO NEED
            symbol: 0.0 #cur_price[symbol]["moment_1d_bwd"] #cur_price[symbol]["moment_1d_fwd"]
            for symbol in cur_price
        }

        cur_query = self.env_data[self.cur_date].get("query_mem", None)
        if cur_query is None:
            cur_query = { # [TODO: percent change]
                symbol: None # type: ignore
                for symbol in cur_price  # type: ignore
            }

        return envDataRecord(
            cur_date = cur_date,
            cur_price = cur_price[self.symbol],
            cur_filing_k = cur_filing_k[self.symbol],
            cur_filing_q = cur_filing_q[self.symbol],
            cur_news = cur_news[self.symbol], #cur_ta
            cur_technical_analysis = cur_technical_analysis[self.symbol],
            cur_record = cur_record[self.symbol],
            cur_query = cur_query[self.symbol],
            finished = False,
        )

    def save_checkpoint(self, path: str, force: bool = False) -> None:
        path = os.path.join(path, "env")
        if os.path.exists(path):
            if force:
                shutil.rmtree(path)
            else:
                raise FileExistsError(f"Path {path} already exists")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, f"env.pkl"), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> "MarketEnvironment":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Path {path} does not exists")
        with open(os.path.join(path, f"env.pkl"), "rb") as f:
            env = pickle.load(f)
        # update
        env.simulation_length = len(env.date_series)
        return env
