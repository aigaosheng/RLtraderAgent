# FinAgent signal prediction
## How to run agent training and predict
### Configure 
- ```./config/config.toml```
Agent configuration such as LLM model, parameters. Currently, focus on using Llama3.1 open-source model
- ```./config/data_log.yaml```
   - Experiment folder setup such as where saving trained model, test result and log
   - Ticker to be predict
   - Training datetime range
   - Testing datetime range
   - whether use LLM analysis on news and sec 10-Q & 10-K report. For news, it can select ```use_finnhub_news_mi = True``` to use processed llm-summary in Finnhub database. Otherwise, need run ```news_mi.py``` to extract insight from raw news article and save to DB (currently save in local postgres)

### Train
- Run ```python finagent_train.py```

### Test
- Run ```python finagent_predict.py```

### Backtest performance evaluate
- Run ```python finAgent/backtest/metric_report.py``` to plot trading signal, PnL loss, stats report such as sharpe ratio, return, ..., using vectorbt backtest. Result save to backtest_result/


