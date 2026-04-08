"""
residual_env.py — Gymnasium environment for Residual SAC.

Architecture:
    action_applied = RBC_baseline(obs) + clip(RL_residual * DELTA_MAX)

The RL agent outputs small corrections in [-1, 1]^4 that get scaled by
RESIDUAL_BOUNDS and added to the rule-based controller's output.  This
guarantees that with zero RL output the system behaves exactly like the
RBC, making training safer and faster.

EnergyPlus runs in a daemon thread (same pattern as drl/eplus_sim.py).
"""

import sys
import os
import datetime
import time
import threading
from typing import Dict, Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

# --- EnergyPlus setup ---
ENERGYPLUS_DIR = r"C:\EnergyPlusV25-2-0"
sys.path.append(ENERGYPLUS_DIR)

from pyenergyplus.api import EnergyPlusAPI

from logger_eplus import logger
from variable_config import SENSOR_DEF, METER_DEF, ACTUATOR_DEF

# --- Import the RBC baseline controller ---
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rbc_scheduled"))
from rbc_model import RBCModel

# ---------------------------------------------------------------------------
# Residual bounds: maximum correction RL can apply on top of RBC
# ---------------------------------------------------------------------------
RESIDUAL_BOUNDS = {
    "heating_setpoint": 2.0,   # ±2 °C
    "cooling_setpoint": 2.0,   # ±2 °C
    "ahu_supply_temp":  2.0,   # ±2 °C
    "supply_fan_flow":  0.3,   # ±0.3 kg/s
}

# Physical actuator limits (hard clamp after residual addition)
ACTUATOR_LIMITS = {
    "heating_setpoint": (18.0, 25.0),
    "cooling_setpoint": (18.0, 25.0),
    "ahu_supply_temp":  (16.0, 21.0),
    "supply_fan_flow":  ( 0.0,  1.0),
}

ACTION_KEYS = ["heating_setpoint", "cooling_setpoint", "ahu_supply_temp", "supply_fan_flow"]

# ---------------------------------------------------------------------------
# Global state shared between E+ callback thread and RL main thread
# ---------------------------------------------------------------------------

api = EnergyPlusAPI()

act_event  = threading.Event()
obs_event  = threading.Event()
stop_event = threading.Event()

eplus_data_collection = []
actions_list = []
eplus_sim_step = 0

_eplus_running = False
_eplus_failed  = False
_eplus_thread  = None
_ep_state      = None
_run_counter   = 0

_handles_initialized = False
_sensor_handles: Dict[str, int] = {}
_actuator_handles: Dict[str, int] = {}
_meter_handles: Dict[str, int] = {}

SAFE_INITIAL_ACTION = {
    "cooling_setpoint": 21.5,
    "heating_setpoint": 21.5,
    "ahu_supply_temp": 19.0,
    "supply_fan_flow": 0.20,
}

POST_WARMUP_HOLD_STEPS = 8
_post_warmup_steps = 0
_warmup_complete_seen = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_get(dic: dict, key: str, default=0.0):
    return dic[key] if key in dic else default


def _init_handles(state) -> bool:
    global _handles_initialized, _sensor_handles, _actuator_handles, _meter_handles
    if _handles_initialized:
        return True
    exch = api.exchange
    if not exch.api_data_fully_ready(state):
        return False
    _meter_handles = {}
    _sensor_handles = {}
    _actuator_handles = {}
    for alias, var_name, key_value, _ in SENSOR_DEF:
        _sensor_handles[alias] = exch.get_variable_handle(state, var_name, key_value)
    for alias, meter_name in METER_DEF:
        _meter_handles[alias] = exch.get_meter_handle(state, meter_name)
    for alias, comp_type, control_type, key_value in ACTUATOR_DEF:
        _actuator_handles[alias] = exch.get_actuator_handle(state, comp_type, control_type, key_value)

    bad = [k for k, v in {**_sensor_handles, **_meter_handles, **_actuator_handles}.items() if v == -1]
    if bad:
        logger.warning("Unresolved E+ handles: %s", bad)
    _handles_initialized = True
    logger.info("EnergyPlus handles initialized")
    return True


def _read_current_timestep(state) -> Dict[str, Any]:
    exch = api.exchange
    data = {
        "year": exch.year(state),
        "month": exch.month(state),
        "day": exch.day_of_month(state),
        "hour": exch.hour(state),
        "minutes": exch.minutes(state),
        "day_of_week": exch.day_of_week(state),
    }
    for key, handle in _sensor_handles.items():
        if key in data:
            continue
        data[key] = exch.get_variable_value(state, handle) if handle != -1 else 0.0
    for key, handle in _meter_handles.items():
        data[key] = exch.get_meter_value(state, handle) if handle != -1 else 0.0
    return data


def _apply_action(state, action_dict: Dict[str, float]):
    exch = api.exchange
    for name, value in action_dict.items():
        handle = _actuator_handles.get(name, -1)
        if handle != -1:
            exch.set_actuator_value(state, handle, float(value))


def callback_function_bp(state) -> None:
    global eplus_sim_step, _post_warmup_steps, _warmup_complete_seen
    try:
        if not _init_handles(state):
            return
        curr = _read_current_timestep(state)
        eplus_data_collection.append(curr)
        eplus_sim_step += 1
        obs_event.set()
        while not act_event.is_set():
            if stop_event.is_set():
                return
            act_event.wait(timeout=0.1)
        act_event.clear()

        in_warmup = api.exchange.warmup_flag(state)
        if in_warmup:
            action_to_apply = SAFE_INITIAL_ACTION
        else:
            if not _warmup_complete_seen:
                _warmup_complete_seen = True
                _post_warmup_steps = 0
            if _post_warmup_steps < POST_WARMUP_HOLD_STEPS:
                action_to_apply = SAFE_INITIAL_ACTION
                _post_warmup_steps += 1
            elif len(actions_list) > 0 and actions_list[-1] is not None:
                action_to_apply = actions_list[-1]
            else:
                action_to_apply = SAFE_INITIAL_ACTION
        _apply_action(state, action_to_apply)
    except Exception as exc:
        logger.exception("Error in EnergyPlus callback: %s", exc)
        obs_event.set()


def run_energyplus(idf_file, weather_file, output_path, callback) -> int:
    global _ep_state, _handles_initialized, eplus_sim_step
    global _eplus_running, _eplus_failed, _run_counter

    logger.info("Starting EnergyPlus — IDF: %s", idf_file)
    if not os.path.isfile(weather_file):
        logger.error("Weather file missing: %s", weather_file)
        _eplus_failed = True
        _eplus_running = False
        obs_event.set()
        return 1

    _handles_initialized = False
    eplus_sim_step = 0
    _eplus_running = True
    _eplus_failed = False

    _run_counter += 1
    run_output_path = os.path.join(output_path, f"run_{_run_counter}")
    os.makedirs(run_output_path, exist_ok=True)

    state = api.state_manager.new_state()
    _ep_state = state
    api.runtime.callback_begin_zone_timestep_after_init_heat_balance(state, callback)
    args = ["-w", weather_file, "-d", run_output_path, idf_file, "-r"]
    result = api.runtime.run_energyplus(state, args)
    logger.info("EnergyPlus finished with exit code %s", result)

    if result != 0:
        _eplus_failed = True
    _eplus_running = False
    obs_event.set()
    try:
        api.state_manager.delete_state(state)
    except Exception:
        pass
    _ep_state = None
    return result


# ---------------------------------------------------------------------------
# Time helper
# ---------------------------------------------------------------------------

def get_time(step_data: Dict[str, Any]) -> datetime.datetime:
    year = int(_safe_get(step_data, "year", 2001))
    month = int(_safe_get(step_data, "month", 1))
    day = int(_safe_get(step_data, "day", 1))
    hour = int(_safe_get(step_data, "hour", 0))
    minute = int(_safe_get(step_data, "minutes", 0))
    if minute >= 60:
        minute = 0
        hour += 1
    if hour >= 24:
        hour = 0
    return datetime.datetime(year, month, day, hour, minute)


# ---------------------------------------------------------------------------
# RBC baseline computation
# ---------------------------------------------------------------------------

def compute_rbc_action(step_data: Dict[str, Any], rbc: RBCModel) -> Dict[str, float]:
    """Run the RBC controller on current observations and return its action dict."""
    outdoor_temp = _safe_get(step_data, "outdoor_temp", 10.0)
    plenum_temp = _safe_get(step_data, "plenum_temp", 22.0)

    # Representative zone temp = mean of 5 zones
    zone_temps = [_safe_get(step_data, f"space{i}_temp", 22.0) for i in range(1, 6)]
    zone_temp = float(np.mean(zone_temps))

    # Max CO2 across zones (RBC uses max for demand ventilation)
    max_co2 = max(_safe_get(step_data, f"space{i}_co2", 400.0) for i in range(1, 6))

    # Total occupancy
    occupancy = sum(_safe_get(step_data, f"space{i}_occ", 0.0) for i in range(1, 6))

    hour = _safe_get(step_data, "hour", 0.0)
    day = _safe_get(step_data, "day_of_week", 1)

    htg, clg, sup_temp, flow = rbc.calculate_setpoints(
        zone_temp=zone_temp,
        outdoor_temp=outdoor_temp,
        return_air_temp=plenum_temp,
        occupancy=occupancy,
        hour=hour,
        day=day,
        co2_concentration=max_co2,
    )
    return {
        "heating_setpoint": htg,
        "cooling_setpoint": clg,
        "ahu_supply_temp":  sup_temp,
        "supply_fan_flow":  flow,
    }


# ---------------------------------------------------------------------------
# Observation helpers
# ---------------------------------------------------------------------------

# Observation space spec: alias → (min, max)
OBS_SPEC = {
    # Environment
    "outdoor_temp":       (-25.0,      40.0),
    "plenum_temp":        (  0.0,      50.0),

    # Zone temperatures, humidity, CO2, occupancy
    "space1_temp":        ( 10.0,      35.0),
    "space1_rh":          (  0.0,     100.0),
    "space1_co2":         (400.0,    2000.0),
    "space1_occ":         (  0.0,      50.0),

    "space2_temp":        ( 10.0,      35.0),
    "space2_rh":          (  0.0,     100.0),
    "space2_co2":         (400.0,    2000.0),
    "space2_occ":         (  0.0,      50.0),

    "space3_temp":        ( 10.0,      35.0),
    "space3_rh":          (  0.0,     100.0),
    "space3_co2":         (400.0,    2000.0),
    "space3_occ":         (  0.0,      50.0),

    "space4_temp":        ( 10.0,      35.0),
    "space4_rh":          (  0.0,     100.0),
    "space4_co2":         (400.0,    2000.0),
    "space4_occ":         (  0.0,      50.0),

    "space5_temp":        ( 10.0,      35.0),
    "space5_rh":          (  0.0,     100.0),
    "space5_co2":         (400.0,    2000.0),
    "space5_occ":         (  0.0,      50.0),

    # Energy meters (J per timestep)
    "electricity_hvac":   (      0.0,  50_000_000.0),
    "gas_total":          (      0.0, 100_000_000.0),

    # Time features
    "hour":               (  0.0,  23.0),
    "day_of_week":        (  1.0,   7.0),

    # RBC baseline actions (so RL sees what it is correcting)
    "rbc_heating_sp":     ( 18.0,  25.0),
    "rbc_cooling_sp":     ( 18.0,  25.0),
    "rbc_supply_temp":    ( 16.0,  21.0),
    "rbc_fan_flow":       (  0.0,   1.0),
}

OBS_KEYS = list(OBS_SPEC.keys())


def get_observations(step_data: Dict[str, Any], rbc_action: Dict[str, float],
                     normalize: bool = True) -> Dict[str, float]:
    """Extract observation dict from E+ data + RBC action."""
    obs = {k: float(_safe_get(step_data, k, 0.0)) for k in OBS_KEYS}

    # Inject RBC baseline actions into observation
    obs["rbc_heating_sp"] = rbc_action["heating_setpoint"]
    obs["rbc_cooling_sp"] = rbc_action["cooling_setpoint"]
    obs["rbc_supply_temp"] = rbc_action["ahu_supply_temp"]
    obs["rbc_fan_flow"] = rbc_action["supply_fan_flow"]

    if normalize:
        for i, key in enumerate(OBS_KEYS):
            lo, hi = OBS_SPEC[key]
            obs[key] = float(2.0 * (np.clip(obs[key], lo, hi) - lo) / (hi - lo + 1e-8) - 1.0)

    return obs


# ---------------------------------------------------------------------------
# Reward (matches competition scoring, per-timestep)
# ---------------------------------------------------------------------------

def get_reward(step_data: Dict[str, Any], residuals: np.ndarray) -> float:
    """Negative cost per timestep + regularization penalty on residual magnitude."""

    timestep_hours = 0.25  # 15-minute step

    # --- Energy cost ---
    elec_j = max(_safe_get(step_data, "electricity_hvac", 0.0), 0.0)
    gas_j  = max(_safe_get(step_data, "gas_total", 0.0), 0.0)
    energy_cost = (elec_j / 3_600_000.0) * 0.11 + (gas_j / 3_600_000.0) * 0.06

    # --- CO2 penalty ---
    co2_penalty = 0.0
    for i in range(1, 6):
        co2 = _safe_get(step_data, f"space{i}_co2", 400.0)
        if co2 > 1220:
            co2_penalty += 50.0 * timestep_hours
        elif co2 > 970:
            co2_penalty += 10.0 * timestep_hours
        elif co2 > 770:
            co2_penalty += 2.0 * timestep_hours

    # --- Temperature penalty (outdoor-temp-dependent bands) ---
    outdoor_temp = _safe_get(step_data, "outdoor_temp", 10.0)
    temp_penalty = 0.0

    # S1/S2/S3 heating limits
    if outdoor_temp <= -20:
        s1_heat, s2_heat, s3_heat = 20.0, 19.0, 18.0
    elif outdoor_temp <= 10:
        frac = (outdoor_temp + 20.0) / 30.0
        s1_heat = 20.0 + frac * 1.0
        s2_heat = 19.0 + frac * 1.0
        s3_heat = 18.0 + frac * 1.0
    else:
        s1_heat, s2_heat, s3_heat = 21.0, 20.0, 19.0

    # S1/S2/S3 cooling limits
    if outdoor_temp <= 10:
        s1_cool, s2_cool, s3_cool = 25.0, 26.0, 27.0
    elif outdoor_temp <= 30:
        frac = (outdoor_temp - 10.0) / 20.0
        s1_cool = 25.0
        s2_cool = 26.0 + frac * 1.0
        s3_cool = 27.0 + frac * 2.0
    else:
        s1_cool, s2_cool, s3_cool = 25.0, 27.0, 29.0

    for i in range(1, 6):
        temp = _safe_get(step_data, f"space{i}_temp", 22.0)
        if temp < s3_heat or temp > s3_cool:
            temp_penalty += 25.0 * timestep_hours
        elif temp < s2_heat or temp > s2_cool:
            temp_penalty += 5.0 * timestep_hours
        elif temp < s1_heat or temp > s1_cool:
            temp_penalty += 1.0 * timestep_hours

    # --- Residual regularization (keep RL close to RBC unless beneficial) ---
    residual_penalty = 0.01 * float(np.sum(residuals ** 2))

    total_cost = energy_cost + co2_penalty + temp_penalty + residual_penalty
    return -total_cost


# ---------------------------------------------------------------------------
# Gymnasium environment
# ---------------------------------------------------------------------------

class ResidualEnergyPlusEnv(gym.Env):
    """Residual SAC environment: RL outputs corrections to an RBC baseline."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rbc = RBCModel()
        self._last_rbc_action = {k: 0.0 for k in ACTION_KEYS}
        self._last_residuals = np.zeros(len(ACTION_KEYS), dtype=np.float32)

        # Action space: residuals in [-1, 1]^4
        self.action_space = Box(-1.0, 1.0, shape=(len(ACTION_KEYS),), dtype=np.float32)

        # Observation space: normalized [-1, 1]
        self.observation_space = Box(-1.0, 1.0, shape=(len(OBS_KEYS),), dtype=np.float32)

        logger.info("action_space: %s", self.action_space)
        logger.info("observation_space: %s (dim=%d)", self.observation_space, len(OBS_KEYS))

        self.rl_data_collection = []

    def _start_energyplus(self):
        global _eplus_thread, _eplus_failed
        global _post_warmup_steps, _warmup_complete_seen
        _post_warmup_steps = 0
        _warmup_complete_seen = False

        stop_event.set()
        act_event.set()
        if _eplus_thread is not None and _eplus_thread.is_alive():
            _eplus_thread.join(timeout=30)

        eplus_data_collection.clear()
        actions_list.clear()
        obs_event.clear()
        act_event.clear()
        stop_event.clear()
        _eplus_failed = False

        logger.info("Starting new EnergyPlus run")
        _eplus_thread = threading.Thread(
            target=run_energyplus,
            args=(self.config["eplus_idf_filename"],
                  self.config["weather_filename"],
                  self.config["eplus_output_path"],
                  callback_function_bp),
            daemon=True,
        )
        _eplus_thread.start()
        self._wait_for_obs()

    def _wait_for_obs(self, timeout_s: float = 30.0):
        deadline = time.monotonic() + timeout_s
        while not obs_event.is_set():
            if _eplus_failed:
                return
            if time.monotonic() > deadline:
                logger.error("Timed out waiting for E+ observation")
                return
            obs_event.wait(timeout=0.05)
        obs_event.clear()

    def _advance_one_step(self):
        act_event.set()
        self._wait_for_obs()

    def calc_state(self, step_data: Dict[str, Any]) -> np.ndarray:
        rbc_action = compute_rbc_action(step_data, self.rbc)
        self._last_rbc_action = rbc_action
        obs_dict = get_observations(step_data, rbc_action, normalize=True)
        return np.array([obs_dict[k] for k in OBS_KEYS], dtype=np.float32)

    def reset(self, seed=None, options=None):
        logger.info("---------- reset -----------")
        super().reset(seed=seed)

        if not _eplus_running or eplus_sim_step >= self.config["total_steps"]:
            self._start_energyplus()
        else:
            logger.info("eplus_sim_step %s — continuing", eplus_sim_step)

        if _eplus_failed or len(eplus_data_collection) == 0:
            return np.zeros(len(OBS_KEYS), dtype=np.float32), {"eplus_failed": True}

        curr = eplus_data_collection[-1]
        observations = self.calc_state(curr)
        return observations, {}

    def step(self, action):
        # action is the RL residual in [-1, 1]^4
        residuals = np.clip(action, -1.0, 1.0)
        self._last_residuals = residuals

        # Compose: RBC baseline + scaled residual
        action_dict = {}
        for i, key in enumerate(ACTION_KEYS):
            base = self._last_rbc_action[key]
            delta = float(residuals[i]) * RESIDUAL_BOUNDS[key]
            lo, hi = ACTUATOR_LIMITS[key]
            action_dict[key] = float(np.clip(base + delta, lo, hi))

        # Enforce heating <= cooling
        if action_dict["heating_setpoint"] > action_dict["cooling_setpoint"]:
            action_dict["heating_setpoint"] = round(action_dict["cooling_setpoint"], 2) - 0.02

        actions_list.append(action_dict)
        self._advance_one_step()

        if _eplus_failed or len(eplus_data_collection) == 0:
            return (np.zeros(len(OBS_KEYS), dtype=np.float32),
                    0.0, True, True, {"eplus_failed": True})

        if eplus_sim_step >= self.config["total_steps"]:
            done, truncated = True, True
        else:
            done, truncated = False, False

        curr = eplus_data_collection[-1]
        observations = self.calc_state(curr)
        reward = get_reward(curr, residuals)

        self.rl_data_collection.append(
            {**curr, **action_dict,
             "reward": reward, "eplus_sim_step": eplus_sim_step,
             "residual_htg": float(residuals[0]),
             "residual_clg": float(residuals[1]),
             "residual_sup": float(residuals[2]),
             "residual_flow": float(residuals[3]),
             })

        return observations, reward, done, truncated, {}

    def close(self):
        global _eplus_thread
        logger.info("Closing ResidualEnergyPlusEnv")
        stop_event.set()
        act_event.set()
        if _eplus_thread is not None and _eplus_thread.is_alive():
            _eplus_thread.join(timeout=30)
        _eplus_thread = None
        super().close()
