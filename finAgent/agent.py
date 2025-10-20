import os
import shutil
import pickle
import logging
from datetime import date, datetime
from .run_type import RunMode
from .memorydb_v2 import BrainDB
from .portfolio import Portfolio
from abc import ABC, abstractmethod
from .chat import ChatOpenAICompatible
from .environment import envDataRecord
from typing import Dict, Union, Any, List
from .reflection import trading_reflection

from pathlib import Path
import yaml
from config.consts import RESET_PORTFOLIO_HISTORY, USE_LONG_SHORT_PORTFOLIO

# module_root_pth = Path(os.path.abspath(__file__)).parent.parent
# with (module_root_pth/"config/data_log.yaml").open("rb") as fp:
#     log_cfg = yaml.safe_load(fp)
# rt_pth = Path(log_cfg["finagent_result_root"])

# model_output_log = rt_pth/log_cfg["log_path"]

CONDITION_ADD_MEM = (RunMode.Train,) #(RunMode.Train,) #

class Agent(ABC):
    @abstractmethod
    def from_config(self, config: Dict[str, Any]) -> "Agent":
        pass

    @abstractmethod
    def step(self) -> None:
        pass


# LLM Agent
class LLMAgent(Agent):
    def __init__(
        self,
        agent_name: str,
        trading_symbol: str,
        character_string: str,
        brain_db: BrainDB,
        chat_config: Dict[str, Any],
        top_k: int = 1,
        look_back_window_size: int = 7,
        fetch_k: int = 20,
        logger_file: logging.Logger = None,
    ):
        # base
        self.counter = 1
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.agent_name = agent_name
        self.trading_symbol = trading_symbol
        self.character_string = character_string
        self.look_back_window_size = look_back_window_size
        self.logger = logger_file
        # self.memory_doc_ids = {}

        # logger
        # self.logger =  logging.getLogger(__name__)
        # self.logger.setLevel(logging.INFO)
        # logging_formatter = logging.Formatter(
        #     "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        #     datefmt="%Y-%m-%d %H:%M:%S",
        # )
        # file_handler = logging.FileHandler(
        #     os.path.join(
        #         model_output_log,
        #         f"{self.trading_symbol}_run.log",
        #     ),
        #     mode="a",
        # )
        # file_handler.setFormatter(logging_formatter)
        # self.logger.handlers.clear()
        # self.logger.addHandler(file_handler)

        # brain db
        self.brain = brain_db

        # portfolio class
        self.portfolio = Portfolio(
            symbol = self.trading_symbol, 
            lookback_window_size = self.look_back_window_size,
            logger_file = self.logger,
        )
        self.chat_config_save = chat_config.copy()
        chat_config = chat_config.copy()
        end_point = chat_config["end_point"]
        model = chat_config["model"]
        system_message = chat_config["system_message"]# truncator
        self.model_name = chat_config["model"]
        self.max_token_short = chat_config.get("max_token_short", None)
        self.max_token_mid = chat_config.get("max_token_mid", None)
        self.max_token_long = chat_config.get("max_token_long", None)
        self.max_token_reflection = chat_config.get("max_token_reflection", None)
        del chat_config["end_point"]
        del chat_config["model"]
        del chat_config["system_message"]

        self.guardrail_endpoint = ChatOpenAICompatible(
            end_point = end_point,
            model = model,
            system_message = system_message,
            other_parameters = chat_config,
        ).guardrail_endpoint()

        # records
        self.reflection_result_series_dict = {}
        self.access_counter = {}

        #latest document records
        self.latest_document_ids = {}

    # def set_logger(self, logger_file):
    #     self.logger = logger_file

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "LLMAgent":
        return cls(
            agent_name = config["general"]["agent_name"],
            trading_symbol = config["general"]["trading_symbol"],
            character_string = config["general"]["character_string"],
            brain_db = BrainDB.from_config(config = config),
            top_k = config["general"].get("top_k", 5),
            chat_config = config["chat"],
            look_back_window_size = config["general"]["look_back_window_size"],
            fetch_k = config["general"].get("fetch_k", 20),
            logger_file = config.get("logger_file", None),
        )

    def _handling_filings(self, cur_date: date, filing_q: str, filing_k: str, run_mode = RunMode.Train) -> None:
        if filing_q:
            if run_mode == RunMode.Train:
                docids = self.brain.add_memory(
                    symbol = self.trading_symbol, date = cur_date, text = filing_q, memory_type="middle_memory"
                )            
            self.latest_document_ids["middle_memory"] = self.brain.prepare_docid(symbol = self.trading_symbol, date = cur_date, text = filing_q, memory_type="middle_memory")
        if filing_k:
            if run_mode == RunMode.Train:
                docids = self.brain.add_memory(
                    symbol = self.trading_symbol,
                    date = cur_date,
                    text = filing_k,
                    memory_type="long_memory",
                )
            self.latest_document_ids["long_memory"] = self.brain.prepare_docid(symbol = self.trading_symbol, date = cur_date, text = filing_k, memory_type="long_memory")

    def _handling_news(self, cur_date: date, news: List[str], run_mode = RunMode.Train) -> None:
        if news:
            if run_mode == RunMode.Train:
                docids = self.brain.add_memory(
                    symbol = self.trading_symbol, date = cur_date, text = news, memory_type="short_memory",
                )
                self.latest_document_ids["short_memory"] = self.brain.prepare_docid(symbol = self.trading_symbol, date = cur_date, text = news, memory_type="short_memory")

    
    def _handling_technical_analysis(self, cur_date: date, technical_analysis: str, run_mode = RunMode.Train) -> None:
        if technical_analysis:
            if run_mode == RunMode.Train:
                docids = self.brain.add_memory(
                    symbol = self.trading_symbol, date = cur_date, text = technical_analysis, memory_type="technical_analysis_memory",
                )
            self.latest_document_ids["technical_analysis_memory"] = self.brain.prepare_docid(symbol = self.trading_symbol, date = cur_date, text = technical_analysis, memory_type="technical_analysis_memory")

    def rerest_latest_docid(self):
        self.latest_document_ids = {}

    def __query_info_for_reflection(self, run_mode: RunMode, cur_query: str, cur_date: datetime, cur_price_info: dict):
        # sourcery skip: low-code-quality: [TODO] retrieve memory
        def merge_documents(rel_doc, rel_doc_id, memory_type):
            if docids := self.latest_document_ids.get(memory_type, None):
                rel_doc_merge, rel_doc_id_merge = [], []
                # docs = self.brain.fetch_memory_by_ids(memory_type = memory_type, docid = docids)
                for doc in docids:
                    # try:
                    #     rel_doc_merge.append(doc.page_content)
                    # except:
                    #     self.logger.info(f"doc = {doc}")
                    #     raise Exception("doc error")
                    rel_doc_merge.append(doc[1])
                    rel_doc_id_merge.append(doc[0])
                for v0, v1 in zip(rel_doc, rel_doc_id):
                    if v1 not in rel_doc_id_merge or v0 not in rel_doc_merge:
                        rel_doc_merge.append(v0)
                        rel_doc_id_merge.append(v1)
                return rel_doc_merge, rel_doc_id_merge
            else:
                return rel_doc, rel_doc_id

        self.logger.info(f"Symbol: {self.trading_symbol}\n")

        memory_type = "technical_analysis_memory"
        cur_technical_analysis_queried, cur_technical_analysis_memory_id = self.brain.query(
            query_text = self.character_string, # [TODO] query mi_price
            top_k = self.top_k,
            symbol = self.trading_symbol,
            memory_type = memory_type,
            fetch_k = self.fetch_k,
            cur_date = cur_date,
        )
        cur_technical_analysis_queried, cur_technical_analysis_memory_id = merge_documents(cur_technical_analysis_queried, cur_technical_analysis_memory_id, memory_type)

        memory_type = "short_memory"
        cur_short_queried, cur_short_memory_id = self.brain.query(
            query_text = self.character_string, # [TODO] query mi_price
            top_k = self.top_k,
            symbol = self.trading_symbol,
            memory_type = memory_type,
            fetch_k = self.fetch_k,
            cur_date = cur_date,
        )
        cur_short_queried, cur_short_memory_id = merge_documents(cur_short_queried, cur_short_memory_id, memory_type)

        for cur_id, cur_memory in zip(cur_short_memory_id, cur_short_queried):
            self.logger.info(f"Top-k Short: {cur_id}: {cur_memory}\n")

        memory_type = "middle_memory"
        cur_mid_queried, cur_mid_memory_id = self.brain.query(
            query_text = self.character_string, #[TODO]promot-opt
            top_k = self.top_k,
            symbol = self.trading_symbol,
            memory_type = memory_type,
            fetch_k = self.fetch_k,
            cur_date = cur_date,
        )
        cur_mid_queried, cur_mid_memory_id = merge_documents(cur_mid_queried, cur_mid_memory_id, memory_type)

        for cur_id, cur_memory in zip(cur_mid_memory_id, cur_mid_queried):
            self.logger.info(f"Top-k Mid: {cur_id}: {cur_memory}\n")

        memory_type = "long_memory"
        cur_long_queried, cur_long_memory_id = self.brain.query(
            query_text = self.character_string,
            top_k = self.top_k,
            symbol = self.trading_symbol,
            memory_type = memory_type,
            fetch_k = self.fetch_k,
            cur_date = cur_date,
        )
        cur_long_queried, cur_long_memory_id = merge_documents(cur_long_queried, cur_long_memory_id, memory_type)

        for cur_id, cur_memory in zip(cur_long_memory_id, cur_long_queried):
            self.logger.info(f"Top-k Long: {cur_id}: {cur_memory}\n")

        memory_type = "reflection_memory"
        cur_reflection_queried, cur_reflection_memory_id = self.brain.query(
            query_text = self.character_string,
            top_k = self.top_k,
            symbol = self.trading_symbol,
            memory_type = memory_type,
            fetch_k = self.fetch_k,
            cur_date = cur_date,
        )
        cur_reflection_queried, cur_reflection_memory_id = merge_documents(cur_reflection_queried, cur_reflection_memory_id, memory_type)

        for cur_id, cur_memory in zip(cur_reflection_memory_id, cur_reflection_queried):
            self.logger.info(f"Top-k Reflection: {cur_id}: {cur_memory}\n")


        # Warning: momemnt must be comparing with past, DO NOT use future info
        cur_moment = cur_price_info  

        if run_mode == RunMode.Test:
            if USE_LONG_SHORT_PORTFOLIO:
                cur_pnl = self.portfolio.get_decision_summary_v2(run_mode)
            else:
                cur_pnl = self.portfolio.get_decision_summary(run_mode)
            cur_moment["investment_summary"] = cur_pnl.tail(self.look_back_window_size) if cur_pnl.shape[0] > 0 else None
            
            if cur_moment["investment_summary"] is not None:
                self.logger.info(f"** Latest investment summary\n{cur_moment['investment_summary'].tail(2)}") 

        # else:
        cur_pnl = self.portfolio.get_trend_summary(run_mode)
        cur_moment["market_trend_info"] = cur_pnl.tail(self.look_back_window_size) if cur_pnl.shape[0] > 0 else None
        
        if cur_moment["market_trend_info"] is not None:
            self.logger.info(f"** Latest market_trend_info summary\n{cur_moment['market_trend_info'].tail(2)}") 
        
        #
        self.logger.info(f"*** current moment -> {cur_moment}")
        
        if run_mode == RunMode.Train:

            return (
                cur_technical_analysis_queried,
                cur_technical_analysis_memory_id,
                cur_short_queried,
                cur_short_memory_id,
                cur_mid_queried,
                cur_mid_memory_id,
                cur_long_queried,
                cur_long_memory_id,
                cur_reflection_queried,
                cur_reflection_memory_id,
                cur_moment,
            )
        elif run_mode == RunMode.Test:
            return (
                cur_technical_analysis_queried,
                cur_technical_analysis_memory_id,
                cur_short_queried,
                cur_short_memory_id,
                cur_mid_queried,
                cur_mid_memory_id,
                cur_long_queried,
                cur_long_memory_id,
                cur_reflection_queried,
                cur_reflection_memory_id,
                cur_moment,  # type: ignore
            )

    def __reflection_on_record(
        self,
        cur_date: date,
        run_mode: RunMode,
        cur_query: str,
        cur_record: Union[float, None] = None, 
        cur_price_info: Dict[str, any] = None,
    ) -> Dict[str, Any]:
        
        if (run_mode == RunMode.Train) and (not cur_record):
            self.logger.info("No record\n")
            return {}
        
        # reflection
        if run_mode == RunMode.Train:
            (
                cur_technical_analysis_queried,
                cur_technical_analysis_memory_id,
                cur_short_queried,
                cur_short_memory_id,
                cur_mid_queried,
                cur_mid_memory_id,
                cur_long_queried,
                cur_long_memory_id,
                cur_reflection_queried,
                cur_reflection_memory_id,
                cur_moment,
            ) = self.__query_info_for_reflection(  # type: ignore, #[TODO] retrieve memory
                run_mode = run_mode,
                cur_query = cur_query,
                cur_date = cur_date,
                cur_price_info = cur_price_info,
            )

            reflection_result = trading_reflection( #[TODO] reward feedback reflection
                cur_date = cur_date,
                symbol = self.trading_symbol,
                run_mode = run_mode,
                endpoint_func = self.guardrail_endpoint,
                technical_analysis_memory = cur_technical_analysis_queried,
                technical_analysis_memory_id = cur_technical_analysis_memory_id,
                short_memory = cur_short_queried,
                short_memory_id = cur_short_memory_id,
                mid_memory = cur_mid_queried,
                mid_memory_id = cur_mid_memory_id,
                long_memory = cur_long_queried,
                long_memory_id = cur_long_memory_id,
                reflection_memory = cur_reflection_queried,
                reflection_memory_id = cur_reflection_memory_id,
                future_record = cur_record,  # type: ignore
                logger=self.logger,
                momentum = cur_moment,
            )
        elif run_mode == RunMode.Test:
            (
                cur_technical_analysis_queried,
                cur_technical_analysis_memory_id,                
                cur_short_queried,
                cur_short_memory_id,
                cur_mid_queried,
                cur_mid_memory_id,
                cur_long_queried,
                cur_long_memory_id,
                cur_reflection_queried,
                cur_reflection_memory_id,
                cur_moment,
            ) = self.__query_info_for_reflection(  # type: ignore
                run_mode = run_mode,
                cur_query = cur_query,
                cur_date = cur_date,
                cur_price_info = cur_price_info,
            )
            reflection_result = trading_reflection(
                cur_date = cur_date,
                symbol = self.trading_symbol,
                run_mode = run_mode,
                endpoint_func = self.guardrail_endpoint,
                technical_analysis_memory = cur_technical_analysis_queried,
                technical_analysis_memory_id = cur_technical_analysis_memory_id,
                short_memory = cur_short_queried,
                short_memory_id = cur_short_memory_id,
                mid_memory = cur_mid_queried,
                mid_memory_id = cur_mid_memory_id,
                long_memory = cur_long_queried,
                long_memory_id = cur_long_memory_id,
                reflection_memory = cur_reflection_queried,
                reflection_memory_id = cur_reflection_memory_id,
                momentum = cur_moment,
                logger = self.logger,
            )

        if (reflection_result is not {}) and ("summary_reason" in reflection_result) and (reflection_result.get("technical_analysis_memory_index", None)
        # and run_mode in CONDITION_ADD_MEM
        ):
            if run_mode == RunMode.Train:
                self.brain.add_memory(
                    symbol = self.trading_symbol,
                    date = cur_date,
                    text = reflection_result["summary_reason"],
                    memory_type = "reflection_memory",
                )
            self.latest_document_ids["reflection_memory"] = self.brain.prepare_docid(symbol = self.trading_symbol, date = cur_date, text = reflection_result["summary_reason"], memory_type="reflection_memory")
            
        else:
            self.logger.info("No reflection result , not converged\n")

        return reflection_result

    def _reflect(
        self,
        cur_date: date,
        run_mode: RunMode,
        cur_query: str,
        cur_record: Union[float, None] = None,
        cur_price_info: Dict[str, any] = None
    ) -> None:
        
        if run_mode == RunMode.Train:
            reflection_result_cur_date = self.__reflection_on_record(
                cur_date = cur_date,
                cur_record = cur_record,
                cur_query = cur_query,
                run_mode = run_mode,
                cur_price_info = cur_price_info,
            )
        else:
            reflection_result_cur_date = self.__reflection_on_record(
                cur_date = cur_date, 
                run_mode = run_mode,
                cur_query = cur_query,
                cur_price_info = cur_price_info,
            )
        self.reflection_result_series_dict[cur_date] = reflection_result_cur_date
        if run_mode == RunMode.Train:
            self.logger.info(
                f"{self.trading_symbol}-Day {cur_date}\nreflection summary: {reflection_result_cur_date.get('summary_reason')}\n\n"
            )
        elif run_mode == RunMode.Test:
            if len(reflection_result_cur_date) != 0:
                self.logger.info(
                    f"!!trading decision: {reflection_result_cur_date['investment_decision']} !! {self.trading_symbol}-Day {cur_date}\ninvestment reason: {reflection_result_cur_date.get('summary_reason')}\n\n"
                )
            else:
                self.logger.info("no decision")

    def _construct_train_actions(self, cur_record: float) -> Dict[str, int]:
        cur_direction = 1 if cur_record > 0 else -1 #[TODO] price eq cur_record==0.0
        return {"direction": cur_direction, "quantity": 1}

    def _portfolio_step(self, cur_action: Dict[str, int]) -> None:
        self.portfolio.record_action(action = cur_action)  # type: ignore
        self.portfolio.update_portfolio_series()

    def __update_technical_analysis_memory_access_counter(
        self,
        feedback: Dict[str, Union[int, date]],
        cur_memory: Dict[str, Any],
    ) -> None:
        if "technical_analysis_memory_index" in cur_memory:
            self.__update_access_counter_sub(
                cur_memory = cur_memory,
                layer_index_name = "technical_analysis_memory_index",
                feedback = feedback,
            )

    def __update_short_memory_access_counter(
        self,
        feedback: Dict[str, Union[int, date]],
        cur_memory: Dict[str, Any],
    ) -> None:
        if "short_memory_index" in cur_memory:
            self.__update_access_counter_sub(
                cur_memory = cur_memory,
                layer_index_name = "short_memory_index",
                feedback = feedback,
            )

    def __update_mid_memory_access_counter(
        self,
        feedback: Dict[str, Union[int, date]],
        cur_memory: Dict[str, Any],
    ) -> None:
        if "middle_memory_index" in cur_memory:
            self.__update_access_counter_sub(
                cur_memory = cur_memory,
                layer_index_name = "middle_memory_index",
                feedback = feedback,
            )

    def __update_long_memory_access_counter(
        self,
        feedback: Dict[str, Union[int, date]],
        cur_memory: Dict[str, Any],
    ) -> None:
        if "long_memory_index" in cur_memory:
            self.__update_access_counter_sub(
                cur_memory = cur_memory,
                layer_index_name = "long_memory_index",
                feedback = feedback,
            )

    def __update_reflection_memory_access_counter(
        self,
        feedback: Dict[str, Union[int, date]],
        cur_memory: Dict[str, Any],
    ) -> None:
        if "reflection_memory_index" in cur_memory:
            self.__update_access_counter_sub(
                cur_memory = cur_memory,
                layer_index_name = "reflection_memory_index",
                feedback = feedback,
            )

    def __update_access_counter_sub(self, cur_memory, layer_index_name, feedback):
        if cur_memory[layer_index_name] is not None:
            cur_ids = []
            for i in cur_memory[layer_index_name]:
                cur_id = i["memory_index"]
                if cur_id not in cur_ids:
                    cur_ids.append(cur_id)
            self.brain.update_access_count_with_feed_back(
                symbol = self.trading_symbol,
                ids = cur_ids,
                feedback = feedback["feedback"],
                memory_type = layer_index_name.strip("_index"),
            )

    @staticmethod
    def __process_test_action(test_reflection_result: Dict[str, Any]) -> Dict[str, int]:
        if (
            test_reflection_result
            and test_reflection_result["investment_decision"] == "buy"
        ):
            return {"direction": 1}
        elif (
            len(test_reflection_result) != 0
            and test_reflection_result["investment_decision"] == "hold"
            or not test_reflection_result
        ):
            return {"direction": 0}
        else:
            return {"direction": -1}

    def _update_access_counter(self):
        if not (feedback := self.portfolio.get_feedback_response()):
            return
        if feedback["feedback"] != 0:
            # update short memory if it is not none
            cur_date = feedback["date"]
            cur_memory = self.reflection_result_series_dict[cur_date]

            self.__update_technical_analysis_memory_access_counter(
                feedback = feedback, cur_memory = cur_memory
            )
            self.__update_short_memory_access_counter(
                feedback = feedback, cur_memory = cur_memory
            )
            self.__update_mid_memory_access_counter(
                feedback = feedback, cur_memory = cur_memory
            )
            self.__update_long_memory_access_counter(
                feedback = feedback, cur_memory = cur_memory
            )
            self.__update_reflection_memory_access_counter(
                feedback = feedback, cur_memory = cur_memory
            )

    def step(
        self,
        market_info: envDataRecord, #TODO: data model key:values,
        run_mode: RunMode,
        query_source: str = "technical_analysis",#technical_analysis_query
    ) -> None:
        # mode assertion
        # if RESET_PORTFOLIO_HISTORY:
        #     if len(self.portfolio.action_series) % self.portfolio.lookback_window_size == 0:
        #         self.portfolio.reset()

        if run_mode not in [RunMode.Train, RunMode.Test]:
            raise ValueError("run_mode should be either Train or Test")
        
        # market info
        cur_date = market_info.cur_date
        cur_price = market_info.cur_price
        cur_filing_k = market_info.cur_filing_k
        cur_filing_q = market_info.cur_filing_q
        cur_news = market_info.cur_news
        cur_technical_analysis = market_info.cur_technical_analysis
        cur_record = round(market_info.cur_record, 4) if run_mode == RunMode.Train else None
        cur_query_mem = market_info.cur_query

        if query_source == "technical_analysis":
            self.character_string = cur_technical_analysis
            self.logger.info("*** Use technical_analysis to retrieve memory")
        elif query_source == "technical_analysis_query":
            self.character_string = cur_query_mem
            self.logger.info("*** Use technical_analysis query prompt to retrieve memory")
        else:
            self.logger.info("*** Use general character prompt to retrieve memory")
            pass

        # 1. handling filings #TODO: index as memory -> LC + meta-data
        if True: #run_mode in CONDITION_ADD_MEM:
            self._handling_filings(
                cur_date = cur_date, filing_q = cur_filing_q, filing_k = cur_filing_k, run_mode =  run_mode # type: ignore
            )

        # 2. handling news
        if True: #run_mode in CONDITION_ADD_MEM:
            self._handling_news(cur_date = cur_date, news = cur_news, run_mode =  run_mode)

        # 3. update the price to portfolio
        if True: #run_mode in CONDITION_ADD_MEM:
            self._handling_technical_analysis(cur_date = cur_date, technical_analysis = cur_technical_analysis, run_mode =  run_mode)

        # 5. 
        # dd = self.portfolio.get_decision_summary(run_mode)


        # 4. update the price to portfolio
        if run_mode in (RunMode.Test,):
            self.portfolio.update_market_info(new_market_price_info = cur_price, cur_date = cur_date)
        else:
            self.portfolio.record_action_train(cur_date, 1 if market_info.cur_price["moment_1d_bwd"] > 0 else -1)


        # self.portfolio.get_trend_summary(run_mode)


        self._reflect(
            cur_date = cur_date,
            run_mode = run_mode,
            cur_query = cur_technical_analysis,
            cur_record = cur_record,
            cur_price_info = cur_price, 
        )

        # 5. construct actions
        if run_mode == RunMode.Train:
            cur_action = self._construct_train_actions(
                cur_record = cur_record  # type: ignore
            )
        elif run_mode == RunMode.Test:
            cur_action = self.__process_test_action(
                test_reflection_result = self.reflection_result_series_dict[cur_date]
            )

        # 6. portfolio step
        if run_mode == RunMode.Test:
            self._portfolio_step(cur_action = cur_action)  # type: ignore
            

        # 7. update the access counter if need to
        self._update_access_counter()

        # 8. brain step
        self.brain.step(cur_date)

        #
        self.rerest_latest_docid()

    def save_checkpoint(self, path: str, force: bool = False) -> None:
        # path = os.path.join(path, self.agent_name)
        if os.path.exists(path):
            if force:
                shutil.rmtree(path)
            else:
                raise FileExistsError(f"Path {path} already exists")
        os.makedirs(path, exist_ok=True)
        os.mkdir(os.path.join(path, "brain"))

        state_dict = {
            "agent_name": self.agent_name,
            "character_string": self.character_string,
            "top_k": self.top_k,
            "counter": self.counter,
            "trading_symbol": self.trading_symbol,
            "portfolio": self.portfolio,
            "chat_config": self.chat_config_save,
            "reflection_result_series_dict": self.reflection_result_series_dict,
            "access_counter": self.access_counter,
            "look_back_window_size": self.look_back_window_size,
            "fetch_k": self.fetch_k,
            "logger_file": self.logger,
        }
        
        with open(os.path.join(path, "state_dict.pkl"), "wb") as f:
            pickle.dump(state_dict, f)

        self.brain.save_checkpoint(path=os.path.join(path, "brain"), force = force)

    @classmethod
    def load_checkpoint(cls, path: str) -> "LLMAgent":
        # load state dict
        with open(os.path.join(path, "state_dict.pkl"), "rb") as f:
            state_dict = pickle.load(f)

        # load brain
        brain = BrainDB.load_checkpoint(path=os.path.join(path, "brain"))
        class_obj = cls(
            agent_name = state_dict["agent_name"],
            trading_symbol = state_dict["trading_symbol"],
            character_string = state_dict["character_string"],
            brain_db = brain,
            top_k = state_dict["top_k"],
            chat_config = state_dict["chat_config"], #
            look_back_window_size = state_dict.get("look_back_window_size", 7),
            fetch_k = state_dict["fetch_k"],
            logger_file = state_dict.get("logger_file", None),
        )
        class_obj.portfolio = state_dict["portfolio"]
        class_obj.reflection_result_series_dict = state_dict[
            "reflection_result_series_dict"
        ]

        class_obj.access_counter = state_dict["access_counter"]
        class_obj.counter = state_dict["counter"]
        return class_obj
