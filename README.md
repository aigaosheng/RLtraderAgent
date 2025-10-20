# FinAgent: Reinforcement learning in Stock signal prediction  
Based on the paper and open-source: "FINMEM: A Performance-Enhanced LLM Trading Agent with Layered Memory and Character Design" (https://github.com/pipiku915/FinMem-LLM-StockTrading)

## Development

I make a major modification on the open-source code. In design, it can support fusion of multiple resources as context, such as  
- Technical analysis
- Stock historical price
- Corporate News 
- Corporate fundamental source

The agent leverages LLM agent to do data analysis, insight extraction, reflection, vector extraction (for RAG). Thus, the token consumption is very high. It is too expensive to use proprietary LLM API such as chatgpt, gemini, et al. In all experiments, open-source model, deployed in local, is used (Running oon 12GB 4070. Only small model can be used). Even this small model, it shows promising result in the selected tickers to be tested. 

In my environment, only stock historical price is available. Thus, the system is only tested and evaluated on the data source.

### Usage

```

# Insight extraction from historical stock price in defined range. Structured data is saved to PostgreSQL db
python finAgent/market_intelligent/price_mi.py

# RL agent model training
python finagent_rl.py

# Live prediction: based on trained model, do trading signal prediction

python finagent_live.py --model FinAgent_result/1105-r5 --train True --start 2024-11-04 --end 2024-11-04 --symbols QQQ


```




