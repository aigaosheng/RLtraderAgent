import sys
import os
from pathlib import Path
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent))
sys.path.append(str(Path(os.path.abspath(__file__)).parent.parent.parent))

import pytz
from datetime import datetime

def dt_norm(x):
    x = pytz.timezone("UTC").localize(datetime.strptime(x.strftime("%Y-%m-%d"), 
    ("%Y-%m-%d")))

    return x


def ml_metric_report(label_pred_df, true_col = "Ground_Direction", pred_col = "Direction"):
    from sklearn import metrics
    import numpy as np
    from collections import OrderedDict

    label_pred_df = label_pred_df.dropna()
    label_pred_df[true_col] = label_pred_df[true_col].astype("int32")
    label_pred_df[pred_col] = label_pred_df[pred_col].astype("int32")
    label_set = {1: "buy", 0: "hold", -1: "sell"}

    report = OrderedDict()
    report[f"#total_samples"] = label_pred_df.shape[0]
    for k, tag in label_set.items():
        true_result = (label_pred_df[true_col] == k).astype("int32").sum()
        report[f"#true_{tag}"] = true_result
        pred_result = (label_pred_df[pred_col] == k).astype("int32").sum()
        report[f"#pred_{tag}"] = pred_result

    for k, tag in label_set.items():
        true_result = (label_pred_df[true_col] == k).astype("int32")
        if true_result.sum() > 0:
            pred_result = (label_pred_df[pred_col] == k).astype("int32")
            report[f"Acc_{tag}"] = round(metrics.accuracy_score(true_result, pred_result), 4)
            report[f"P_{tag}"] = round(metrics.precision_score(true_result, pred_result, zero_division = np.nan), 4)
            report[f"R_{tag}"] = round(metrics.recall_score(true_result, pred_result, zero_division = np.nan), 4)
            report[f"F1_{tag}"] = round(metrics.f1_score(true_result, pred_result, zero_division = np.nan), 4)
            report[f"AUC_{tag}"] = round(metrics.roc_auc_score(true_result, pred_result), 4)

    report[f"Acc"] = round(metrics.accuracy_score(label_pred_df[true_col], label_pred_df[pred_col]), 4)
    report[f"F1_macro"] = round(metrics.f1_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro", zero_division = np.nan), 4)
    try:
        report[f"AUC_macro"] = round(metrics.roc_auc_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro"), 4)
    except:
        pass
    
    return report
    # f1 = metrics.f1_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro", zero_division = np.nan)
    # auc = metrics.roc_auc_score(label_pred_df[true_col], label_pred_df[pred_col], average = "macro")
    # print(f"{tag}, {y_true.shape}, {y_true.shape} -> {f1}")
