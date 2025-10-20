# sourcery skip: dont-import-test-modules
from rich import print
import logging
import guardrails as gd
from datetime import date
from .run_type import RunMode
from pydantic import BaseModel, Field
from httpx import HTTPStatusError
from guardrails.validators import ValidChoices
from typing import List, Callable, Dict, Union, Any, Tuple
from .chat import LongerThanContextError
from .prompts import (
    technical_analysis_memory_id_desc,
    short_memory_id_desc,
    mid_memory_id_desc,
    long_memory_id_desc,
    reflection_memory_id_desc,
    train_prompt,
    train_memory_id_extract_prompt,
    train_trade_reason_summary,
    train_investment_info_prefix,
    test_prompt,
    test_trade_reason_summary,
    test_memory_id_extract_prompt,
    test_invest_action_choice,
    test_investment_info_prefix,
    test_sentiment_explanation,
    test_momentum_explanation,
    portfolio_reflection,
)

from config.consts import TRAIN_SIGNAL_LOOKFOWARD_DAY, USE_PORTFOLIO_REFLECTION_AGENT, MOMENT_WINDOW_SIZE, PREDICT_SIGNAL_LOOKFOWARD_DAY, REFLECTION_TREND_WINDOW_SIZE_TRAIN, REFLECTION_TREND_WINDOW_SIZE_PREDICT, REFLECTION_TREND_WINDOW_SIZE_PREDICT_MAX, USE_TECH_IND_TRAIN, USE_TECH_IND_PREDICT, USE_MARKET_TREND, USE_PORTFOLIO_REFLECTION

from finAgent.tech_signal.price2ti import prepare_prompt
import toml
from pathlib import Path
import os
# USE_TECH_IND = True
ta_config_file = str(Path(os.path.abspath(__file__)).parent/"tech_signal/config_ta.toml")
ta_cfg = toml.load(ta_config_file)


# MOMENT_WINDOW_SIZE = 5
# TRAIN_SIGNAL_LOOKFOWARD_DAY = 1
# USE_PORTFOLIO_REFLECTION_AGENT = True

class response_model_portfolio_reflect(BaseModel):
    """Reflection on the portfolio profit and loss"""
    portfolio_analysis: str = Field(description="in-depth reasoning and analysis on portfolio and market trend")
    recommend_improvement: str = Field(description="suggest improvement")
    # improvement: str = Field(description="improvement feedback")

def _train_memory_factory(memory_layer: str, id_list: List[int]):
    class Memory(BaseModel):
        memory_index: int = Field(
            ...,
            description=train_memory_id_extract_prompt.format(memory_layer = memory_layer),
            validators = [ValidChoices(id_list, on_fail = "reask")],  # type: ignore
        )

    return Memory


def _test_memory_factory(memory_layer: str, id_list: List[int]):
    class Memory(BaseModel):
        memory_index: int = Field(
            ...,
            description = test_memory_id_extract_prompt.format(memory_layer = memory_layer),
            validators = [ValidChoices(id_list)],  # type: ignore
        )

    return Memory

# train + test reflection model
def _train_reflection_factory(
    technical_analysis_id_list: List[int],
    short_id_list: List[int],
    mid_id_list: List[int],
    long_id_list: List[int],
    reflection_id_list: List[int],
):
    Price_taMem = _train_memory_factory("technical_analysis-level", technical_analysis_id_list)
    LongMem = _train_memory_factory("long-level", long_id_list)
    MidMem = _train_memory_factory("mid-level", mid_id_list)
    ShortMem = _train_memory_factory("short-level", short_id_list)
    ReflectionMem = _train_memory_factory("reflection-level", reflection_id_list)

    class InvestInfo(BaseModel):
        if reflection_id_list:
            reflection_memory_index: List[ReflectionMem] = Field(
                ...,
                description = reflection_memory_id_desc,
            )
        if long_id_list:
            long_memory_index: List[LongMem] = Field(
                ...,
                description = long_memory_id_desc,
            )
        if mid_id_list:
            middle_memory_index: List[MidMem] = Field(
                ...,
                description = mid_memory_id_desc,
            )
        if short_id_list:
            short_memory_index: List[ShortMem] = Field(
                ...,
                description = short_memory_id_desc,
            )
        if technical_analysis_id_list:
            technical_analysis_memory_index: List[Price_taMem] = Field(
                ...,
                description = technical_analysis_memory_id_desc,
            )
        summary_reason: str = Field(
            ...,
            description = train_trade_reason_summary,
        )

    return InvestInfo


def _test_reflection_factory(
    technical_analysis_id_list: List[int],
    short_id_list: List[int],
    mid_id_list: List[int],
    long_id_list: List[int],
    reflection_id_list: List[int],
):
    Price_taMem = _test_memory_factory("technical_analysis-level", technical_analysis_id_list)
    LongMem = _test_memory_factory("long-level", long_id_list)
    MidMem = _test_memory_factory("mid-level", mid_id_list)
    ShortMem = _test_memory_factory("short-level", short_id_list)
    ReflectionMem = _test_memory_factory("reflection-level", reflection_id_list)

    class InvestInfo(BaseModel):
        investment_decision: str = Field(
            ...,
            description = test_invest_action_choice,
            validators = [ValidChoices(choices = ["buy", "sell", "hold"])],  # type: ignore
        )
        summary_reason: str = Field(
            ...,
            description = test_trade_reason_summary,
        )
        if technical_analysis_id_list:
            technical_analysis_memory_index: List[Price_taMem] = Field(
                ...,
                description = technical_analysis_memory_id_desc,
            )

        if short_id_list:
            short_memory_index: List[ShortMem] = Field(
                ...,
                description = short_memory_id_desc,
            )
        if mid_id_list:
            middle_memory_index: List[MidMem] = Field(
                ...,
                description = mid_memory_id_desc,
            )
        if long_id_list:
            long_memory_index: List[LongMem] = Field(
                ...,
                description = long_memory_id_desc,
            )
        if reflection_id_list:
            reflection_memory_index: List[ReflectionMem] = Field(
                ...,
                description = reflection_memory_id_desc,
            )

    return InvestInfo


def _format_memories(
    technical_analysis_memory: Union[List[str], None] = None,
    technical_analysis_memory_id: Union[List[int], None] = None,
    short_memory: Union[List[str], None] = None,
    short_memory_id: Union[List[int], None] = None,
    mid_memory: Union[List[str], None] = None,
    mid_memory_id: Union[List[int], None] = None,
    long_memory: Union[List[str], None] = None,
    long_memory_id: Union[List[int], None] = None,
    reflection_memory: Union[List[str], None] = None,
    reflection_memory_id: Union[List[int], None] = None,
) -> Tuple[
    List[str],
    List[int],
    List[str],
    List[int],
    List[str],
    List[int],
    List[str],
    List[int],
    List[str],
    List[int],
]: #[TODO: prepare prompt for reflection]
    # add placeholder information if not memory is available
    # each memory has a duplicate because guardrails::ValidChoices does not support single choice
    if (technical_analysis_memory is None) or len(technical_analysis_memory) == 0:
        technical_analysis_memory = ["No price-technical-analysis information.", "No price-technical-analysis information."]
        technical_analysis_memory_id = [-1, -1]
    elif len(technical_analysis_memory) == 1:
        technical_analysis_memory = [technical_analysis_memory[0], technical_analysis_memory[0]]
        technical_analysis_memory_id = [technical_analysis_memory_id[0], technical_analysis_memory_id[0]]  # type: ignore

    if (short_memory is None) or len(short_memory) == 0:
        short_memory = ["No short-term information.", "No short-term information."]
        short_memory_id = [-1, -1]
    elif len(short_memory) == 1:
        short_memory = [short_memory[0], short_memory[0]]
        short_memory_id = [short_memory_id[0], short_memory_id[0]]  # type: ignore

    if (mid_memory is None) or len(mid_memory) == 0:
        mid_memory = ["No mid-term information.", "No mid-term information."]
        mid_memory_id = [-1, -1]
    elif len(mid_memory) == 1:
        mid_memory = [mid_memory[0], mid_memory[0]]
        mid_memory_id = [mid_memory_id[0], mid_memory_id[0]]  # type: ignore

    if (long_memory is None) or len(long_memory) == 0:
        long_memory = ["No long-term information.", "No long-term information."]
        long_memory_id = [-1, -1]
    elif len(long_memory) == 1:
        long_memory = [long_memory[0], long_memory[0]]
        long_memory_id = [long_memory_id[0], long_memory_id[0]]  # type: ignore

    if (reflection_memory is None) or len(reflection_memory) == 0:
        reflection_memory = [
            "No reflection-term information.",
            "No reflection-term information.",
        ]
        reflection_memory_id = [-1, -1]
    elif len(reflection_memory) == 1:
        reflection_memory = [reflection_memory[0], reflection_memory[0]]
        reflection_memory_id = [reflection_memory_id[0], reflection_memory_id[0]]  # type: ignore

    return (
        technical_analysis_memory,
        technical_analysis_memory_id,
        short_memory,
        short_memory_id,
        mid_memory,
        mid_memory_id,
        long_memory,
        long_memory_id,
        reflection_memory,
        reflection_memory_id,
    )


def _delete_placeholder_info(validated_output: Dict[str, Any]) -> Dict[str, Any]:
    if "reflection_memory_index" in validated_output and (
        (validated_output["reflection_memory_index"])
        and (validated_output["reflection_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["reflection_memory_index"]

    if "long_memory_index" in validated_output and (
        (validated_output["long_memory_index"])
        and (validated_output["long_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["long_memory_index"]

    if "middle_memory_index" in validated_output and (
        (validated_output["middle_memory_index"])
        and (validated_output["middle_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["middle_memory_index"]

    if "short_memory_index" in validated_output and (
        (validated_output["short_memory_index"])
        and (validated_output["short_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["short_memory_index"]

    if "technical_analysis_memory_index" in validated_output and (
        (validated_output["technical_analysis_memory_index"])
        and (validated_output["technical_analysis_memory_index"][0]["memory_index"] == -1)
    ):
        del validated_output["technical_analysis_memory_index"]

    return validated_output


def _add_momentum_info(momentum: dict, investment_info: str, runmode: int) -> str:
    if True:#runmode == RunMode.Test:
        dinfo = {
            "moment_short_bwd": 3,
            "moment_mid_bwd": 10,
            "moment_long_bwd": 20,
        }
        # prefix = "past"
        moment_direction = {"bwd": "past"}
    else:
        dinfo = {
            "moment_short_fwd": 3,
            "moment_mid_fwd": 10,
            "moment_long_fwd": 20,
        }
        # prefix = "next"
        moment_direction = {"fwd": "next"}

    # moment_direction = {"bwd": "past", "fwd": "next"}

    if runmode == RunMode.Train:
        signal_lk_day = TRAIN_SIGNAL_LOOKFOWARD_DAY
    else:
        signal_lk_day = PREDICT_SIGNAL_LOOKFOWARD_DAY

    threshold = 0.0
    momentum_info = []
    for ky, kv in momentum.items():
        if not ky.startswith("moment"):
            continue
        nm = ky.split("_")
        nday = int(nm[1].strip("d"))
        if nday == signal_lk_day or nm[-1] not in moment_direction:
            continue
        prefix = moment_direction[nm[-1]]

        # Moment selection
        if int(nday) >= MOMENT_WINDOW_SIZE or kv is None:
            continue
        
        #
        # momentum_now = momentum.get(ky, None)
        # if momentum_now:
        if kv < -threshold:
            mktv = "negative"
        elif kv > threshold:
            mktv = "positive"
        else:
            mktv = "zero"
        momentum_info.append(f"The cumulative return of {prefix} {nday} days for this stock is {mktv}.")

        # if momentum_now < -threshold:
        #     momentum_info.append(
        #         f"The cumulative return of {prefix} {kv} days for this stock is negative."
        #     )
        # elif momentum_now > threshold:
        #     momentum_info.append(
        #         f"The cumulative return of {prefix} {kv} days for this stock is positive."
        #     )
        # else:
        #     momentum_info.append(
        #         f"The cumulative return of {prefix} {kv} days for this stock is zero."
        #     )
    if len(momentum_info):
        investment_info += "\n".join(momentum_info) + "\n"
    else:
        investment_info += "NOT AVAILABLE" + "\n"

    return investment_info

def format_invest_block(title, mem_id, mem_doc):
    investment_now = ["\n"]
    investment_now.append(f"## {title}")
    investment_now.append("### Today's result:")

    if len(mem_id) == 2 and (mem_id[0] == mem_id[1]):
        investment_now.append("\n".join(
            [f"\n#### Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mem_id, mem_doc)]
        ))
    else:
        investment_now.append("\n".join(
            [f"\n#### Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mem_id[:1], mem_doc[:1])]
        ))
        investment_now.append("\n### Retrieved past results:")
        investment_now.append("\n".join(
            [f"\n#### Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mem_id[1:], mem_doc[1:])]
        ))
    investment_now.append("\n")
    return "\n".join(investment_now)

def format_invest_block_reflection(title, mem_id, mem_doc):
    investment_now = ["\n"]
    investment_now.append(f"## {title}")
    investment_now.append("\n### Retrieved past results:")
    investment_now.append("\n".join(
        [f"\n#### Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mem_id, mem_doc)]
    ))
    investment_now.append("\n")
    return "\n".join(investment_now)

def _train_response_model_invest_info(
    cur_date: date,
    symbol: str,
    future_record: Dict[str, float | str],
    technical_analysis_memory: List[str],
    technical_analysis_memory_id: List[int],
    short_memory: List[str],
    short_memory_id: List[int],
    mid_memory: List[str],
    mid_memory_id: List[int],
    long_memory: List[str],
    long_memory_id: List[int],
    reflection_memory: List[str],
    reflection_memory_id: List[int],
    momentum: Dict[Any, None] = None,
):
    # pydantic reflection model
    response_model = _train_reflection_factory(
        technical_analysis_id_list = technical_analysis_memory_id,
        short_id_list = short_memory_id,
        mid_id_list = mid_memory_id,
        long_id_list = long_memory_id,
        reflection_id_list = reflection_memory_id,
    )

    # investment info + memories, strftime
    investment_info_stack = []
    investment_info_now = train_investment_info_prefix.format(
        cur_date = cur_date.strftime("%Y-%m-%d"), symbol = symbol, future_record = f"{round(future_record * 100, 4)}%", lookfoward_day = TRAIN_SIGNAL_LOOKFOWARD_DAY
    )
    # investment_info += f"\n\n{investment_info2}\n"
    investment_info_now += "\n"
    investment_info_stack.append(investment_info_now)

    if momentum:
        investment_now = "## Stock momentum information\n"
        investment_now = _add_momentum_info(momentum, investment_now, RunMode.Train)
        investment_now += "\n"

        if USE_MARKET_TREND:
            trd = momentum.get("market_trend_info", None)
        else:
            trd = None
        if trd is not None and trd.shape[0] >= REFLECTION_TREND_WINDOW_SIZE_TRAIN:
            trd = trd.tail(REFLECTION_TREND_WINDOW_SIZE_PREDICT_MAX + 1)[:-1]
            hist_trend_info = f"### Market trend information in the past {trd.shape[0]} days\n{trd}\n"
            investment_now += f"\n{hist_trend_info}\n\n"

            # mkd_trend_info = self.portfolio.get_trend_summary(run_mode)

        investment_info_stack.append(investment_now)

    if USE_TECH_IND_TRAIN:
        prompt_now = prepare_prompt(symbol, cur_date.strftime("%Y-%m-%d"), window_len = 365, ta_config = ta_cfg, source_price="yfinance", use_fundamental=False, use_news=False, use_analyst=False, use_chartist_text=False, use_chartist_image=False, use_download_chartist=False)

        title = "## Forecast actions for next day using technical analysis"
        investment_now = f"{title}\n The information is given in the following. Please consolidate into analysis and reasoning. \n\n{prompt_now['user_prompt']}\n\n"
        investment_info_stack.append(investment_now)

    if technical_analysis_memory:
        # investment_now += "\nToday's result:\n"
        # investment_now += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(technical_analysis_memory_id[:1], technical_analysis_memory[:1])]
        # )
        # investment_now += "\nRetrieved past results:\n"
        # investment_now += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(technical_analysis_memory_id[1:], technical_analysis_memory[1:])]
        # )
        # investment_now += "\n>>>\n"

        # title = "Market intelligence analysis on historical price"
        title = "Market intelligence summary on technical analysis"
        investment_now = format_invest_block(title, technical_analysis_memory_id, technical_analysis_memory)

        #
        investment_info_stack.append(investment_now)
        
    if short_memory:
        # investment_info += "<<<\nMarket intelligence summary on short-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(short_memory_id, short_memory)]
        # )
        # investment_info += "\n>>>\n\n"
        title = "Market intelligence summary on short-term information"
        investment_now = format_invest_block(title, short_memory_id, short_memory)
        investment_info_stack.append(investment_now)

    if mid_memory:
        # investment_info += "<<<\nMarket intelligence summary on mid-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mid_memory_id, mid_memory)]
        # )
        # investment_info += "\n>>>\n\n"

        title = "Market intelligence summary on mid-term information"
        investment_now = format_invest_block(title, mid_memory_id, mid_memory)
        investment_info_stack.append(investment_now)

    if long_memory:
        # investment_info += "<<<\nMarket intelligence summary on long-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(long_memory_id, long_memory)]
        # )
        # investment_info += "\n>>>\n\n"

        title = "Market intelligence summary on long-term information"
        investment_now = format_invest_block(title, long_memory_id, long_memory)
        investment_info_stack.append(investment_now)

    if reflection_memory:
        # investment_now = "<<<\nThe reflection-term information\n"
        # investment_now += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(reflection_memory_id, reflection_memory)]
        # )
        # investment_now += "\n>>>"

        title = "The reflection-term information"
        investment_now = format_invest_block_reflection(title, reflection_memory_id, reflection_memory)

        investment_info_stack.append(investment_now)

    investment_info = "\n".join(investment_info_stack)

    return response_model, investment_info


def _test_response_model_invest_info(
    cur_date: date,
    symbol: str,
    technical_analysis_memory: List[str],
    technical_analysis_memory_id: List[int],
    short_memory: List[str],
    short_memory_id: List[int],
    mid_memory: List[str],
    mid_memory_id: List[int],
    long_memory: List[str],
    long_memory_id: List[int],
    reflection_memory: List[str],
    reflection_memory_id: List[int],
    # momentum: Union[int, None] = None,
    momentum: Dict[Any, None] = None,
    endpoint_func = None,
    logger = None
):
    # pydantic reflection model
    response_model = _test_reflection_factory(
        technical_analysis_id_list = technical_analysis_memory_id,
        short_id_list = short_memory_id,
        mid_id_list = mid_memory_id,
        long_id_list = long_memory_id,
        reflection_id_list = reflection_memory_id,
    )

    # investment info + memories
    investment_info_stack = []
    investment_info_now = test_investment_info_prefix.format(
        symbol = symbol, cur_date = cur_date.strftime("%Y-%m-%d")
    )
    investment_info_now += "\n"
    investment_info_stack.append(investment_info_now)

    if momentum:
        investment_now = "## Stock momentum information\n"
        investment_now += test_momentum_explanation
        investment_now = _add_momentum_info(momentum, investment_now, RunMode.Test)
        investment_now += "\n\n"
        investment_info_stack.append(investment_now)

        if USE_MARKET_TREND:
            trd = momentum.get("market_trend_info", None)
        else:
            trd = None
        if trd is not None and trd.shape[0] >= REFLECTION_TREND_WINDOW_SIZE_TRAIN:
            trd = trd.tail(REFLECTION_TREND_WINDOW_SIZE_PREDICT_MAX + 1)[:-1]
            hist_trend_info = f"### Market trend information in the past {trd.shape[0]} days\n{trd}\n"
            investment_now += f"\n{hist_trend_info}\n\n"


        if USE_PORTFOLIO_REFLECTION and (invest_review := momentum.get("investment_summary", None)) is not None:
            ####
            if USE_PORTFOLIO_REFLECTION_AGENT:
                improvement_reflection = "NOT AVAILABLE"
                if invest_review.shape[0] >= REFLECTION_TREND_WINDOW_SIZE_PREDICT:
                    latest_market_info = f"## Latest market information\n{technical_analysis_memory[0]}\n"

                    trd = ",".join(invest_review["daily_market_trend"].to_list())
                    hist_trend_info = f"## Market trend information in the past {invest_review.shape[0]} days\n{trd}\n"
                    # latest_market_info += hist_trend_info

                    invest_review = latest_market_info + f"## Portfolio record\n{invest_review}\n"
                    guard = gd.Guard.from_pydantic(output_class = response_model_portfolio_reflect, prompt = portfolio_reflection)

                    try: #technical_analysis_memory_id
                        # , validated_output
                        validated_outcomes = guard(
                            endpoint_func,
                            prompt_params = {"investment_info": invest_review}, #, "biz_date": cur_date.strftime("%Y-%m-%d")},
                            output_class = response_model_portfolio_reflect, 
                            prompt = portfolio_reflection, 
                            num_reasks = 1, #1
                        )
                        if (validated_outcomes.validated_output is not None) and (isinstance(validated_outcomes.validated_output, dict)
                        ):
                            improvement_reflection = validated_outcomes.validated_output["portfolio_analysis"] + "\n" + validated_outcomes.validated_output["recommend_improvement"] 

                            if len(improvement_reflection) < 1:
                                logger.info(f"** investment reflection empty")
                    except:
                        logger.info(f"** investment reflection fail")
                        pass
                    # print(f"** Latest PnL -> {invest_review.tail(1)}")
                    
                investment_now = f"""## Reflection on past investment decision

                {improvement_reflection}
                """

                if logger:
                    logger.info(f"{improvement_reflection}")
            else:
                investment_now = f"""## Past investment decision and profit/loss
                You are given the information of past predicted trading action assisted by you, cumulative profit and loss, and and actual market trend in DATAFRAME format:\n

                {invest_review}
                """

            investment_info_stack.append(investment_now)

    if USE_TECH_IND_PREDICT:
        prompt_now = prepare_prompt(symbol, cur_date.strftime("%Y-%m-%d"), window_len = 365, ta_config = ta_cfg, source_price="yfinance", use_fundamental=False, use_news=False, use_analyst=False, use_chartist_text=False, use_chartist_image=False, use_download_chartist=False)

        title = "## Forecast actions for next day using technical analysis"
        investment_now = f"{title}\n The information is given in the following. Please carefully consolidate into the reasoning and forecast trading decision. \n\n{prompt_now['user_prompt']}\n\n"
        investment_info_stack.append(investment_now)


    if technical_analysis_memory:
        # investment_now += "\nToday's result:\n"
        # investment_now += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(technical_analysis_memory_id[:1], technical_analysis_memory[:1])]
        # )
        # investment_now += "\nRetrieved past results:\n"
        # investment_now += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(technical_analysis_memory_id[1:], technical_analysis_memory[1:])]
        # )
        # investment_now += "\n>>>\n"

        # title = "Market intelligence analysis on historical price"
        title = "Market intelligence summary on technical analysis"
        investment_now = format_invest_block(title, technical_analysis_memory_id, technical_analysis_memory)
        investment_info_stack.append(investment_now)


    if short_memory:
        # investment_info += "<<<\nMarket intelligence summary on short-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(short_memory_id, short_memory)]
        # )
        # investment_info += "\n>>>\n\n"
        title = "Market intelligence summary on short-term information"
        investment_now = format_invest_block(title, short_memory_id, short_memory)
        investment_info_stack.append(investment_now)

    if mid_memory:
        # investment_info += "<<<\nMarket intelligence summary on mid-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(mid_memory_id, mid_memory)]
        # )
        # investment_info += "\n>>>\n\n"

        title = "Market intelligence summary on mid-term information"
        investment_now = format_invest_block(title, mid_memory_id, mid_memory)
        investment_info_stack.append(investment_now)

    if long_memory:
        # investment_info += "<<<\nMarket intelligence summary on long-term information:\n"
        # investment_info += "\n".join(
        #     [f"Document-id: {i[0]}\n{i[1].strip()}" for i in zip(long_memory_id, long_memory)]
        # )
        # investment_info += "\n>>>\n\n"

        title = "Market intelligence summary on long-term information"
        investment_now = format_invest_block(title, long_memory_id, long_memory)
        investment_info_stack.append(investment_now)

    if reflection_memory:
        title = "The reflection-term information"
        investment_now = format_invest_block_reflection(title, reflection_memory_id, reflection_memory)
        investment_info_stack.append(investment_now)


    investment_info = "\n\n".join(investment_info_stack)

    return response_model, investment_info


def trading_reflection(
    cur_date: date,
    endpoint_func: Callable[[str], str],
    symbol: str,
    run_mode: RunMode,
    logger: logging.Logger,
    momentum: Union[int, None] = None,
    future_record: Union[Dict[str, float | str], None] = None,
    technical_analysis_memory: Union[List[str], None] = None,
    technical_analysis_memory_id: Union[List[int], None] = None,
    short_memory: Union[List[str], None] = None,
    short_memory_id: Union[List[int], None] = None,
    mid_memory: Union[List[str], None] = None,
    mid_memory_id: Union[List[int], None] = None,
    long_memory: Union[List[str], None] = None,
    long_memory_id: Union[List[int], None] = None,
    reflection_memory: Union[List[str], None] = None,
    reflection_memory_id: Union[List[int], None] = None,
) -> Dict[str, Any]:
    # format memories
    (
        technical_analysis_memory,
        technical_analysis_memory_id,
        short_memory,
        short_memory_id,
        mid_memory,
        mid_memory_id,
        long_memory,
        long_memory_id,
        reflection_memory,
        reflection_memory_id,
    ) = _format_memories( #[TODO] prepare message of reflection 
        technical_analysis_memory = technical_analysis_memory,
        technical_analysis_memory_id = technical_analysis_memory_id,
        short_memory = short_memory,
        short_memory_id = short_memory_id,
        mid_memory = mid_memory,
        mid_memory_id = mid_memory_id,
        long_memory = long_memory,
        long_memory_id = long_memory_id,
        reflection_memory = reflection_memory,
        reflection_memory_id = reflection_memory_id,
    )

    if run_mode == RunMode.Train:
        response_model, investment_info = _train_response_model_invest_info(
            cur_date = cur_date,
            symbol = symbol,
            future_record = future_record,  # type: ignore
            technical_analysis_memory = technical_analysis_memory,
            technical_analysis_memory_id = technical_analysis_memory_id,
            short_memory = short_memory,
            short_memory_id = short_memory_id,
            mid_memory = mid_memory,
            mid_memory_id = mid_memory_id,
            long_memory = long_memory,
            long_memory_id = long_memory_id,
            reflection_memory = reflection_memory,
            reflection_memory_id = reflection_memory_id,
            momentum = momentum
        )
        cur_prompt = train_prompt #[TODO] system prompt
    else:
        response_model, investment_info = _test_response_model_invest_info( #[TODO] return user message, response format
            cur_date = cur_date,
            symbol = symbol,
            technical_analysis_memory = technical_analysis_memory,
            technical_analysis_memory_id = technical_analysis_memory_id,
            short_memory = short_memory,
            short_memory_id = short_memory_id,
            mid_memory = mid_memory,
            mid_memory_id = mid_memory_id,
            long_memory = long_memory,
            long_memory_id = long_memory_id,
            reflection_memory = reflection_memory,
            reflection_memory_id = reflection_memory_id,
            momentum = momentum,

            endpoint_func = endpoint_func,
            logger = logger,
        )
        cur_prompt = test_prompt

    # prompt + validated output
    # from guardrails.hub import ProfanityFree
    # guard = gd.Guard().use(ProfanityFree())


    guard = gd.Guard.from_pydantic(output_class = response_model, prompt = cur_prompt)

    try:
        # , validated_output
        # logger.info(f"*** {investment_info}")
        validated_outcomes = guard(
            endpoint_func,
            prompt_params = {"investment_info": investment_info}, #, "biz_date": cur_date.strftime("%Y-%m-%d")},
            output_class = response_model, 
            prompt = cur_prompt, 
            num_reasks = 1, #1
        )
        logger.info("Guardrails Raw LLM Outputs")
        for i, o in enumerate(guard.history[0].raw_outputs):
            logger.info(f"Reask {i}")
            logger.info(o)
            logger.info("\n\n")
        # print(guard.history.last.tree)
        if (validated_outcomes.validated_output is None) or (
            not isinstance(validated_outcomes.validated_output, dict)
        ):
            logger.info(f"** reflection failed for {symbol}")
            if run_mode == RunMode.Train:
                return {"summary_reason": validated_outcomes.__dict__['reask'].__dict__['fail_results'][0].__dict__['error_message'], "technical_analysis_memory_index": None, "short_memory_index": None, "middle_memory_index": None, "long_memory_index": None, "reflection_memory_index": None,}
            else:
                return {"investment_decision" : "hold", "summary_reason": validated_outcomes.__dict__['reask'].__dict__['fail_results'][0].__dict__['error_message'], "technical_analysis_memory_index": None, "short_memory_index": None, "middle_memory_index": None, "long_memory_index": None, "reflection_memory_index": None}
        ret = _delete_placeholder_info(validated_outcomes.validated_output)

        return ret

    except Exception as e:
        if isinstance(e.__context__, LongerThanContextError):
            raise LongerThanContextError from e
        
        logger.info("Wrong again!!!!!")
        logger.error(e)
        return _delete_placeholder_info({})
