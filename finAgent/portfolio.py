import polars as pl
import numpy as np
from datetime import date, datetime
from annotated_types import Gt
from typing import Dict, Annotated, Union
from pydantic import BaseModel
from collections import OrderedDict
import pandas as pd
from finAgent.run_type import RunMode
import logging

class PriceStructure(BaseModel):
    price: Annotated[float, Gt(0)]

class PortfolioRecord(BaseModel):
    dt: datetime
    long_signal: int = 0
    short_signal: int = 0
    long_holdings: int = 0
    short_holdings: int = 0
    # pnl: float = 0.0
    # symbol: str = ""

class Portfolio:
    def __init__(self, symbol: str, 
                 lookback_window_size: int = 7,
                 logger_file: logging.Logger = None
    ) -> None:
        self.cur_date = None
        self.symbol = symbol
        self.action_series = OrderedDict()
        self.action_series_train = OrderedDict()
        self.market_price = None
        self.day_count = 0
        self.date_series = []
        self.holding_shares = 0
        self.market_price_series = np.array([])
        self.portfolio_share_series = np.array([])
        self.lookback_window_size = lookback_window_size
        self.market_moment_series = []
        #
        # Porfolio db structure
        self.porfolio_db = [] #
        self.logger = logger_file

    def reset(self) -> None:
        self.cur_date = None
        # self.symbol = symbol
        self.action_series = OrderedDict()
        self.action_series_train = OrderedDict()
        self.market_price = None
        self.day_count = 0
        self.date_series = []
        self.holding_shares = 0
        self.market_price_series = np.array([])
        self.portfolio_share_series = np.array([])
        self.market_moment_series = []
        self.porfolio_db = []

    def update_market_info(self, new_market_price_info: float, cur_date: date) -> None:
        # PriceStructure.model_validate({"price": new_market_price_info["Close"]})
        self.market_price = new_market_price_info
        self.cur_date = cur_date
        self.date_series.append(cur_date)
        self.day_count += 1
        self.market_price_series = np.append(
            self.market_price_series, new_market_price_info
        )
        self.market_moment_series.append(new_market_price_info)

    def record_action(self, action: Dict[str, int]) -> None:
        self.holding_shares += action["direction"]
        self.action_series[self.cur_date] = action["direction"]

        #Update records
        pre_record = self.porfolio_db[-1] if self.porfolio_db else None
        if pre_record:
            pre_action = pre_record.long_signal + pre_record.short_signal
            if action["direction"] == 1:
                if pre_action == -1:
                    short_holding = 0
                    long_holding = action["direction"]
                elif pre_action == 1:
                    short_holding = pre_record.short_holdings
                    long_holding = pre_record.long_holdings + action["direction"]
                else:
                    short_holding = 0
                    long_holding = pre_record.long_holdings  + action["direction"]
                long_signal = action["direction"]
                short_signal = 0
            elif action["direction"] == -1:
                if pre_action == 1:
                    short_holding = action["direction"]
                    long_holding = 0
                elif pre_action == -1:
                    short_holding = pre_record.short_holdings + action["direction"]
                    long_holding = pre_record.long_holdings
                else:
                    short_holding = pre_record.short_holdings + action["direction"]
                    long_holding = 0
                short_signal = action["direction"]
                long_signal = 0
            else:
                long_signal = 0
                short_signal = 0
                short_holding = pre_record.short_holdings
                long_holding = pre_record.long_holdings
        else:
            short_holding, long_holding, long_signal, short_signal = 0, 0, 0, 0
            short_holding = 1 if action["direction"] == -1 else 0
            long_holding = 1 if action["direction"] == 1 else 0
            long_signal = action["direction"] if action["direction"] == 1 else 0
            short_signal = action["direction"] if action["direction"] == -1 else 0

        self.porfolio_db.append(PortfolioRecord(
            dt = self.cur_date,
            long_signal = long_signal,
            short_signal = short_signal,
            long_holdings = long_holding,
            short_holdings = short_holding,
        )
        )
        self.logger.info(f"** porfolio_db -> {pd.DataFrame(self.porfolio_db)}")

    def record_action_train(self, cur_date, action) -> None:
        self.action_series_train[cur_date] = action


    def get_action_df(self) -> pl.DataFrame:
        temp_dict = {"date": [], "symbol": [], "direction": []}
        for date in self.action_series:
            temp_dict["date"].append(date)
            temp_dict["symbol"].append(self.symbol)
            temp_dict["direction"].append(self.action_series[date])
        return pl.DataFrame(temp_dict)

    def get_decision_summary(self, runmode): # -> pl.DataFrame:
        def signal_fmt(v):
            if v > 0:
                return "bullish" #"buy" #"rise" #
            elif v < 0:
                return "bearish" #"sell" #"down" #
            else:
                return "flattening" #"flat" #

        # temp_dict = {"date": [], "symbol": [], "predict_action": [], "profit_loss": [], "daily_market_trend": []}
        temp_dict = {"date": [], "predict_action": [], "daily_market_trend": [], "profit_loss": []}
        # price_dif = np.diff(self.market_price_series)
        if runmode == RunMode.Train:

            price_dif = [v["moment_1d_fwd"]  * v["Close"] for v in self.market_moment_series] #for train
        else:
            tmp_market_moment_series = self.market_moment_series[1:][-self.lookback_window_size:]
            price_dif = [v["moment_1d_bwd"] / (1.0 + v["moment_1d_bwd"]) * v["Close"] for v in tmp_market_moment_series]
        
        if len(self.portfolio_share_series) > self.lookback_window_size:
            tmp_portfolio_share_series = self.portfolio_share_series[-self.lookback_window_size:]
            tmp_portfolio_share_series = tmp_portfolio_share_series - self.portfolio_share_series[-(self.lookback_window_size+1)]
            tmp_action_series = OrderedDict(list(self.action_series.items())[-self.lookback_window_size:])
        else:
            tmp_portfolio_share_series = self.portfolio_share_series
            tmp_action_series = self.action_series

        temp = np.cumsum(
            # (price_dif[:-1] * self.portfolio_share_series)
            (price_dif * tmp_portfolio_share_series)
        )
        cvt_signal = {1: "buy", -1: "sell", 0: "hold"}
        
        for k, date in enumerate(tmp_action_series):
            temp_dict["date"].append(date.strftime("%Y-%m-%d"))
            # temp_dict["symbol"].append(self.symbol)
            temp_dict["predict_action"].append(cvt_signal[tmp_action_series[date]])
            # temp_dict["daily_market_trend"].append("rise" if price_dif[k] > 0 else "down")
            temp_dict["daily_market_trend"].append(signal_fmt(price_dif[k])) #"buy" if price_dif[k] > 0 else "sell")
            # temp_dict["profit_loss"].append(temp[k-1] if k >0 else 0.0)
            temp_dict["profit_loss"].append(temp[k])

            # temp_dict["holding_share"].append(self.portfolio_share_series[k])
        temp_dict = pd.DataFrame(temp_dict).set_index("date")

        return temp_dict

    def get_decision_summary_v2(self, runmode): # -> pl.DataFrame:
        def signal_fmt(v):
            if v > 0:
                return "bullish" #"buy" #"rise" #
            elif v < 0:
                return "bearish" #"sell" #"down" #
            else:
                return "flattening" #"flat" #

        temp_dict = {"date": [], "predict_action": [], "daily_market_trend": [], "profit_loss": []}
        if runmode == RunMode.Train:
            price_dif = [v["moment_1d_fwd"]  * v["Close"] for v in self.market_moment_series] #for train
        else:
            tmp_market_moment_series = self.market_moment_series[1:][-self.lookback_window_size:]
            price_dif = [v["moment_1d_bwd"] / (1.0 + v["moment_1d_bwd"]) * v["Close"] for v in tmp_market_moment_series]
        
        if len(self.porfolio_db) > self.lookback_window_size:
            tmp_portfolio_db = self.porfolio_db[-self.lookback_window_size:]
            tmp_portfolio_share_series_long = []
            tmp_portfolio_share_series_short = []
            for k, d in enumerate(tmp_portfolio_db):
                # tmp_portfolio_share_series_long.append(d.long_holdings)
                # tmp_portfolio_share_series_short.append(d.short_holdings)
                hld_ct = tmp_portfolio_share_series_long[-1] + d.long_signal if k > 0 else d.long_signal
                tmp_portfolio_share_series_long.append(hld_ct)
                hld_ct = tmp_portfolio_share_series_short[-1] + d.short_signal if k > 0 else d.short_signal
                tmp_portfolio_share_series_short.append(hld_ct)

            # tmp_portfolio_share_series = tmp_portfolio_share_series - self.porfolio_db[-(self.lookback_window_size+1)]
            # tmp_action_series = OrderedDict(list(self.action_series.items())[-self.lookback_window_size:])
        else:
            # tmp_portfolio_share_series = self.porfolio_db
            # tmp_action_series = self.action_series
            tmp_portfolio_db = self.porfolio_db
            tmp_portfolio_share_series_long = []
            tmp_portfolio_share_series_short = []
            for d in tmp_portfolio_db:
                tmp_portfolio_share_series_long.append(d.long_holdings)
                tmp_portfolio_share_series_short.append(d.short_holdings)

        tmp_portfolio_share_series_long = np.array(tmp_portfolio_share_series_long)
        tmp_portfolio_share_series_short = np.array(tmp_portfolio_share_series_short)

        self.logger.info(f"** tmp_portfolio_share_series_long = {tmp_portfolio_share_series_long}")
        self.logger.info(f"** tmp_portfolio_share_series_short = {tmp_portfolio_share_series_short}")

        temp_long = np.cumsum(
            # (price_dif[:-1] * self.portfolio_share_series)
            (price_dif * tmp_portfolio_share_series_long)
        )
        temp_short = np.cumsum(
            # (price_dif[:-1] * self.portfolio_share_series)
            (price_dif * tmp_portfolio_share_series_short)
        )
        temp = temp_long + temp_short
        cvt_signal = {1: "buy", -1: "sell", 0: "hold"}
        
        for k, dd in enumerate(tmp_portfolio_db):
            temp_dict["date"].append(dd.dt.strftime("%Y-%m-%d"))
            # temp_dict["symbol"].append(self.symbol)
            temp_dict["predict_action"].append(cvt_signal[dd.long_signal + dd.short_signal])
            # temp_dict["daily_market_trend"].append("rise" if price_dif[k] > 0 else "down")
            temp_dict["daily_market_trend"].append(signal_fmt(price_dif[k])) #"buy" if price_dif[k] > 0 else "sell")
            # temp_dict["profit_loss"].append(temp[k-1] if k >0 else 0.0)
            temp_dict["profit_loss"].append(temp[k])

            # temp_dict["holding_share"].append(self.portfolio_share_series[k])
        temp_dict = pd.DataFrame(temp_dict).set_index("date")

        return temp_dict
        
    def get_trend_summary(self, runmode): # -> pl.DataFrame:
        temp_dict = {"date": [], "daily_market_trend": []}
        if runmode == RunMode.Train:
            if len(self.action_series_train) > self.lookback_window_size:
                tmp_action_series = OrderedDict(list(self.action_series_train.items())[-self.lookback_window_size:])
            else:
                tmp_action_series = self.action_series_train
        else:
            if len(self.action_series) > self.lookback_window_size:
                tmp_action_series = OrderedDict(list(self.action_series.items())[-self.lookback_window_size:])
            else:
                tmp_action_series = self.action_series

        cvt_signal = {1: "bullish", -1: "bearish", 0: "flattening"}
        
        for k, date in enumerate(tmp_action_series):
            temp_dict["date"].append(date.strftime("%Y-%m-%d"))
            # temp_dict["symbol"].append(self.symbol)
            temp_dict["daily_market_trend"].append(cvt_signal[tmp_action_series[date]])

            # temp_dict["holding_share"].append(self.portfolio_share_series[k])
        temp_dict = pd.DataFrame(temp_dict).set_index("date")

        return temp_dict    

    def update_portfolio_series(self) -> None:
        self.portfolio_share_series = np.append(
            self.portfolio_share_series, self.holding_shares
        )

    def get_feedback_response(self) -> Union[Dict[str, Union[int, date]], None]:
        if True: #self.day_count <= self.lookback_window_size:
            return None 
        
        price_dif = [v["moment_1d_bwd"] / (1.0 + v["moment_1d_bwd"]) * v["Close"] for v in self.market_moment_series]
        # price_dif = np.diff(self.market_price_series)

        if len(price_dif) != len(
            self.portfolio_share_series[:-1]
        ):
            temp = np.cumsum(
                (
                    price_dif[:-1]
                    * self.portfolio_share_series[:-1]
                )[-self.lookback_window_size :]
            )[-1]
        else:
            temp = np.cumsum(
                (price_dif * self.portfolio_share_series[:-1])[
                    -self.lookback_window_size :
                ]
            )[-1]

        if temp > 0:
            return {
                "feedback": 1,
                "date": self.date_series[-self.lookback_window_size],
            }
        elif temp < 0:
            return {
                "feedback": -1,
                "date": self.date_series[-self.lookback_window_size],
            }
        else:
            return {
                "feedback": 0,
                "date": self.date_series[-self.lookback_window_size],
            }

    def get_moment(self, moment_window: int = 3) -> Union[Dict[str, int], None]:
        if True: #self.day_count <= moment_window:
            return self.market_moment_series[-1]
        
        # price_dif = [v["moment_1d_bwd"] / (1.0 + v["moment_1d_bwd"]) * v["Close"] for v in self.market_moment_series]
        v = self.market_moment_series[-1]
        # temp = v["moment_short_bwd"] / (1.0 + v["moment_short_bwd"]) * v["Close"] 
        temp = v["moment_short_bwd"]
        # price_dif = np.diff(self.market_price_series)

        # temp = np.cumsum(price_dif[-moment_window:])[-1]

        if temp > 0:
            return {
                "moment": 1,
                "date": self.date_series[-1], #[-moment_window],
            }

        elif temp < 0:
            return {
                "moment": -1,
                "date": self.date_series[-1], #[-moment_window],
            }

        else:
            return {
                "moment": 0,
                "date": self.date_series[-1], #self.date_series[-moment_window],
            }
