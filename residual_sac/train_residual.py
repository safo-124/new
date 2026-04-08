"""
train_residual.py — Train a Residual SAC agent.

No behavioral cloning needed — the RBC IS the baseline.
The RL agent learns small corrections on top of the RBC.

Pipeline:
    1. Create train + eval environments
    2. Train SAC (residual actions only)
    3. Save best model via EvalCallback
"""

import os

import numpy as np
import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

from residual_env import ResidualEnergyPlusEnv, OBS_KEYS, ACTION_KEYS


# =========================================================================
# PATHS
# =========================================================================

IDF_FILE     = os.path.join("..", "DOAS_wNeutralSupplyAir_wFanCoilUnits.idf")
WEATHER_FILE = os.path.join("..", "FIN_TR_Tampere.Satakunnankatu.027440_TMYx.2004-2018.epw")
MODEL_DIR    = "models"
TRAIN_OUT    = "residual_output/train"
EVAL_OUT     = "residual_output/eval"


# =========================================================================
# SIMULATION SETTINGS
# =========================================================================

TIMESTEP_INTERVAL = 15                     # minutes per step
TOTAL_STEPS       = 96 * 365 + 576         # one year at 15-min + warmup


# =========================================================================
# Config builder
# =========================================================================

def _build_config(idf, weather, output_path, phase):
    return {
        "eplus_idf_filename": idf,
        "weather_filename":   weather,
        "eplus_output_path":  output_path,
        "phase":              phase,
        "interval":           TIMESTEP_INTERVAL,
        "total_steps":        TOTAL_STEPS,
    }


train_config = _build_config(IDF_FILE, WEATHER_FILE, TRAIN_OUT, "learn")
eval_config  = _build_config(IDF_FILE, WEATHER_FILE, EVAL_OUT,  "test")


# =========================================================================
# Evaluation helper
# =========================================================================

def evaluate_policy(model, env, csv_prefix="residual_eval"):
    """Run one full-year evaluation and save CSV with obs + actions + residuals."""
    obs, _ = env.reset()
    done, truncated = False, False
    rows = []

    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        next_obs, reward, done, truncated, _ = env.step(action)

        row = {name: float(obs[i]) for i, name in enumerate(OBS_KEYS)}
        row.update({name: float(action[i]) for i, name in enumerate(ACTION_KEYS)})
        row["reward"] = float(reward)
        row["done"] = done
        row["truncated"] = truncated
        rows.append(row)
        obs = next_obs

    df = pd.DataFrame(rows)
    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    path = f"{csv_prefix}_{ts}.csv"
    df.to_csv(path, index=False)
    print(f"Saved evaluation ({len(df)} steps): {path}")
    return df


# =========================================================================
# Main
# =========================================================================

if __name__ == "__main__":

    os.makedirs(MODEL_DIR, exist_ok=True)

    train_env = Monitor(ResidualEnergyPlusEnv(train_config))
    eval_env  = Monitor(ResidualEnergyPlusEnv(eval_config))

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(MODEL_DIR, "best_residual_sac"),
        log_path=os.path.join(MODEL_DIR, "eval_logs"),
        eval_freq=25_000,
        deterministic=True,
        render=False,
        n_eval_episodes=1,
    )

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1e-4,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef=0.05,       # higher exploration; small action space
        verbose=1,
        tensorboard_log=os.path.join(MODEL_DIR, "tb_logs"),
        policy_kwargs=dict(net_arch=[256, 256]),
    )

    print("=" * 60)
    print("Starting Residual SAC training — 100k steps")
    print(f"  Obs dim: {len(OBS_KEYS)}, Action dim: {len(ACTION_KEYS)}")
    print(f"  RBC baseline: rbc_scheduled")
    print("=" * 60)

    model.learn(
        total_timesteps=100_000,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save(os.path.join(MODEL_DIR, "residual_sac_final"))
    print("Training complete. Final model saved.")

    # --- Final evaluation ---
    print("Running final full-year evaluation...")
    eval_env2 = Monitor(ResidualEnergyPlusEnv(eval_config))
    evaluate_policy(model, eval_env2, csv_prefix="residual_sac_final_eval")
    eval_env2.close()

    train_env.close()
    eval_env.close()
