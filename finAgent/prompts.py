# memory ids
technical_analysis_memory_id_desc = "The document ids of market intelligence summary on technical analysis"
short_memory_id_desc = "The document ids of market intelligence summary on the short-term"
mid_memory_id_desc = "The document ids of market intelligence summary on the middle-term"
long_memory_id_desc = "The document ids of market intelligence summary on the long-term"
reflection_memory_id_desc = "The document ids of reflection-term "

# technical_analysis_memory_id_desc = "The id of information on market intelligence summary on technical analysis"
# short_memory_id_desc = "The id of information on market intelligence summary on th e short-term"
# mid_memory_id_desc = "The id of information on market intelligence summary on the middle-term"
# long_memory_id_desc = "The id of information on market intelligence summary on the long-term information"
# reflection_memory_id_desc = "The id of information on reflection-term "

train_memory_id_extract_prompt = "Provide the piece of information related the most to the investment decisions in the {memory_layer} memory?"

test_memory_id_extract_prompt = "Provide the piece of information related most to your investment decisions in the {memory_layer} memory?"

train_memory_id_extract_prompt_v1 = "Provide the piece of information related the most to the investment decisions from mainstream sources such as the investment suggestions major fund firms such as ARK, Two Sigma, Bridgewater Associates, etc. in the {memory_layer} memory?"

test_memory_id_extract_prompt_v1 = "Provide the piece of information related most to your investment decisions in the {memory_layer} memory?"

# trade summary
train_trade_reason_summary_v1 = "Given a professional trader's trading suggestion, can you explain to me why the trader drive such a decision with the information provided to you?"

train_trade_reason_summary = "in-depth analysis, insights and reasoning using at least 100 words."

test_trade_reason_summary_v1 = "Given the information of text and the summary of the stock price movement. Please explain the reason why you make the investment decision."

test_trade_reason_summary = "in-depth analysis, insights and reasoning to drive trading decision using at least 100 words."

test_invest_action_choice = "Given the information, please make an investment decision: buy, sell or hold the stock"

test_sentiment_explanation = """For example, positive news about a company can lift investor sentiment, encouraging more buying activity which in turn can push stock prices higher. 
Conversely, negative news can dampen investor sentiment, leading to selling pressure and a decrease in stock prices.
News about competitors can also have a ripple effect on a company's stock price. 
For instance, if a competitor announces a groundbreaking new product, other companies in the industry might see their stock prices fall as investors anticipate a loss of market share. The positive score, neutral score and negative score are sentiment score. 
Sentiment score involves evaluating and interpreting subjective information in text data to understand the sentiments, opinions, or emotions expressed.
The positive score, neutral score, and negative scores are ratios for proportions of text that fall in each category (so these should all add up to be 1).
These are the most useful metrics if you want to analyze the context & presentation of how sentiment is conveyed or embedded in rhetoric for a given sentence.
"""

test_momentum_explanation = """The information below provides a summary of stock price fluctuations over the previous few days, which is the "Momentum" of a stock. It reflects the trend of a stock.
"""

test_momentum_explanation_v1 = """The information below provides a summary of stock price fluctuations over the previous few days, which is the "Momentum" of a stock. It reflects the trend of a stock. Momentum is based on the idea that securities that have performed well in the past will continue to perform well, and conversely, securities that have performed poorly will continue to perform poorly.
"""

# investment info
train_investment_info_prefix = "The current date is {cur_date}. Here are the observed market fact for {symbol}, the cumulative return between current day and the next {lookfoward_day}-day is: {future_record}\n\n"

train_investment_info_prefix_v1 = "The current date is {cur_date}. Here are the observed financial market facts: for {symbol}, the cumulative return between the next trading day and the current trading day is: {future_record}\n\n"

train_investment_info_prefix_DIFF = "The current date is {cur_date}. Here are the observed financial market facts: for {symbol}, the price difference between the next trading day and the current trading day is: {future_record}\n\n"

test_investment_info_prefix = "The ticker of the stock to be analyzed is {symbol} and the current date is {cur_date}\n\n"

# You act as a professional trader. Your ojective is to analyze the reason that drives the price movement.

train_prompt = """
Given these information, can you explain to me why the financial market fluctuation from current day to the next day behaves like this? Let's think step by step. Extract insights and summarize the reason to explain the observed market fact.

Your should provide a summary information and the id of the information to support your summary.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number, "technical_analysis_memory_index": number}
"""

# Please consider past predict action and actual market daily trend. When predict action do not match dily trend, which means wrong predict action, please increase prediction accuracy. 
# Please consider the momentum of the historical stock price. When cumulative return is positive or zero, you are a risk-seeking investor.


test_prompt =  """ 
You act as a professional, risk-adaptive trader, leveraging long-short strategy to maximize trading opportunities at any market condition. When cumulative return is positive or zero, you are a risk-seeking investor. When cumulative return is negative, you are risk-aware investor. 

Given these information, can you make an investment decision? Just summarize the reason of the decision.
You should provide exactly one of the following investment decisions: buy or sell.
When it is really hard to make a 'buy'-or-'sell' decision, you could go with 'hold' option.
You also need to provide the id of the information to support your decision.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"investment_decision": string, "summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number, "technical_analysis_memory_index": number}

"""
# xml_suffix_prompt_v2_wo_none, complete_xml_suffix_v2

# #When the cumulative return is positive, you are a risk-seeking investor and chase the high-risk, high-reward opportunities in stock market.
# But when the cumulative return is negative, you are a risk-averse investor and prioritize stability and steady growth in stock market.   
#You act as a professional trader. You investigate your past return and try best to improve forescasting signal accuracy. 


portfolio_reflection = """
Given the latest market information and historical daily trading records, which is DATAFRAME format with first column as Date and followed by column of predict trading action, actual market daily trend, and profit/loss in the last. Can you explain to me why the profit/loss of the trading strategy behaves like this? Can you forecast market trend to assist trading prediction? Your report uses at least 100 words.

DO NOT EXPOSE CODE.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"portfolio_analysis": string, "recommend_improvement": string}
"""

portfolio_reflection_3 = """You act as a trader to evaluate the daily profit and loss according the trading action. In the following, you are given the daily predict action, actual market daily trend, and accumulate profit/loss. Can you explain to me why the porfolio profit and loss behaves like this? Let's think step by step. Analyze the past trading action. Propose action to improve the porfolio profit.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"improvement": string}
"""

portfolio_reflection_2 = """Given these information, can you explain to me why the porfolio profit and loss behaves like this? Let's think step by step in order to improve the porfolio profit and reduce the loss.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"improvement": string}
"""

test_prompt_OLD =  """ 
Given these information, can you make an investment decision? Just summarize the reason of the decision.
please consider the momentum of the historical stock price.
When cumulative return is positive or zero, you are a risk-seeking investor.
please consider how much share of the stock the investor holds now.   
You should provide exactly one of the following investment decisions: buy or sell.
When it is really hard to make a 'buy'-or-'sell' decision, you could go with 'hold' option.
You also need to provide the id of the information to support your decision.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"investment_decision": string, "summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number, "technical_analysis_memory_index": number}

"""

test_prompt_3 =  """ 
Given these information, can you make an investment decision? Just summarize the reason of the decision.

You are given three momentum values of stock price, i.e. short term (3 days), middle term (10 days) and long term (20 days). 

You are given the past investment action assisted by you and corresponding cumulative total return.

When cumulative return is positive or zero, you are a risk-seeking investor.

You should provide exactly one of the following investment decisions: buy or sell.

When it is really hard to make a 'buy'-or-'sell' decision, you could go with 'hold' option.
You also need to provide the id of the information to support your decision.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"investment_decision": string, "summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number, "technical_analysis_memory_index": number}

"""


test_prompt_2 =  """ 
Given these information, can you make an investment decision? Just summarize the reason of the decision.
please consider the momentum of the historical stock price.
When cumulative return is positive or zero, you are a risk-seeking investor.
please consider how much share of the stock the investor holds now.   
You should provide exactly one of the following investment decisions: buy or sell.
When it is really hard to make a 'buy'-or-'sell' decision, you could go with 'hold' option.
You also need to provide the id of the information to support your decision.

---
${investment_info}
---

${gr.complete_xml_suffix_v2}

Your output should strictly conforms the following json format without any additional contents: {"investment_decision": string, "summary_reason": string, "short_memory_index": number, "middle_memory_index": number, "long_memory_index": number, "reflection_memory_index": number, "technical_analysis_memory_index": number}

"""
