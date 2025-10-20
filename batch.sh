# Insight extraction from historical stock price in defined range. Structured data is saved to PostgreSQL db
python finAgent/market_intelligent/price_mi.py

# RL agent model training
python finagent_rl.py

# Live prediction: based on trained model, do trading signal prediction

python finagent_live.py --model FinAgent_result/1105-r5 --train True --start 2024-11-04 --end 2024-11-04 --symbols QQQ

