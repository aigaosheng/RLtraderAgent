import math
import random

from pathlib import Path
import toml
import os

rt_pth = Path(os.path.abspath(__file__)).parent.parent
CONFIG_MEM = toml.load(str(rt_pth/"config/config.toml"))

def recency_score(delta_life, mem_type):
    """
    recency score, decay with increasing life
    params:
    delta_life: int, datetime.now() - published_date
    decay_const: int, short 14, mid 90, long 365
    """
    decay_const = CONFIG_MEM[mem_type]["decay_params"]["recency_factor"]
    
    s = math.exp(-delta_life / decay_const)

    return s

def importance_score(delta_life, mem_type): #alpha, prob_dist = [0.8,0.15,0.05], importance_list = [40.0, 60.0, 80.0], scale = 80):
    """
    importance score,
    params:
    delta_life: int, datetime.now() - published_date
    alpha: float, short 0.9, mid 0.967, long 0.988
    prob_dist: short = (0.8,0.15,0.05), mid = (0.05, 0.8, 0.15), long = (0.05,0.15,0.8)
    """
    alpha = CONFIG_MEM[mem_type]["decay_params"]["importance_factor"]
    importance_list = CONFIG_MEM[mem_type]["sample_value"]
    prob_dist = CONFIG_MEM[mem_type]["sample_dist"]
    scale = max(importance_list)
    simp = random.choices(importance_list, weights = prob_dist, k = 1)
    s = min(simp[0] * math.pow(alpha, delta_life) / scale, 1.0)

    return s

def merge_score(rel, rec = 0.0, imp = 0.0):
    return rel + rec + imp


# s = recency_score(5, "technical_analysis_memory")
# s1 = importance_score(5, "short_memory")