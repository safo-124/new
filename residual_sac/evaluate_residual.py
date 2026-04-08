"""
evaluate_residual.py — Load a trained Residual SAC model and run a full-year eval.
"""

import os
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from residual_env import ResidualEnergyPlusEnv, OBS_KEYS, ACTION_KEYS


IDF_FILE     = os.path.join("..", "DOAS_wNeutralSupplyAir_wFanCoilUnits.idf")
WEATHER_FILE = os.path.join("..", "FIN_TR_Tampere.Satakunnankatu.027440_TMYx.2004-2018.epw")
MODEL_PATH   = os.path.join("models", "residual_sac_final")
EVAL_OUT     = "residual_output/final_eval"

TIMESTEP_INTERVAL = 15
TOTAL_STEPS       = 96 * 365 + 576


def evaluate(model_path, config, csv_prefix="residual_eval"):
    env = Monitor(ResidualEnergyPlusEnv(config))
    model = SAC.load(model_path, env=env)

    obs, _ = env.reset()
    done, truncated = False, False
    rows = []

    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        next_obs, reward, done, truncated, _ = env.step(action)

        row = {name: float(obs[i]) for i, name in enumerate(OBS_KEYS)}
        row.update({f"residual_{name}": float(action[i]) for i, name in enumerate(ACTION_KEYS)})
        row["reward"] = float(reward)
        rows.append(row)
        obs = next_obs

    env.close()

    df = pd.DataFrame(rows)
    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    path = f"{csv_prefix}_{ts}.csv"
    df.to_csv(path, index=False)
    print(f"Saved evaluation ({len(df)} steps): {path}")
    return df


if __name__ == "__main__":
    config = {
        "eplus_idf_filename": IDF_FILE,
        "weather_filename":   WEATHER_FILE,
        "eplus_output_path":  EVAL_OUT,
        "phase":              "test",
        "interval":           TIMESTEP_INTERVAL,
        "total_steps":        TOTAL_STEPS,
    }
    evaluate(MODEL_PATH, config, csv_prefix="residual_sac_eval")
