from finAgent import LLMAgent
import pandas as pd
if __name__ == '__main__':
    # agent = LLMAgent.load_checkpoint("./data/08_test_checkpoint/agent_1")
    agent = LLMAgent.load_checkpoint("FinAgent_result/20241109-20220101-20221231-20241108-r1/train_checkpoint/agent_TSLA")
    x = pd.DataFrame.from_dict(agent.reflection_result_series_dict, orient = "index")
    y = x[["summary_reason", "investment_decision"]]

    sng = {'hold': 0, 'buy': 1, 'sell': -1}    
    def ff(x):
        try:
            return int(sng[x.lower()])
        except:
            return None        
    yy = x['investment_decision'].apply(ff)
    df = agent.portfolio.get_action_df()
    y1 = df.to_pandas()[['date','direction']]
    # df.write_csv("tsla_gpt3.5.csv")