import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    error = prediction - y
    # NASA asymmetric score: late maintenance (overestimated RUL) penalized more.
    score = np.expm1(np.clip(np.where(error < 0, -error/13, error/10), 0, 700))
    return {"mae": float(mean_absolute_error(y, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": float(r2_score(y, prediction)) if len(y)>1 and np.var(y)>0 else None,
            "nasa_score": float(np.sum(score))}
