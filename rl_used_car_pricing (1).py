"""
RL Mini Project: Analyzing Selling Price of Used Cars
======================================================
Deep Q-Network (DQN) agent that learns to optimally price used cars.

Supports all 4 uploaded datasets — merged & unified automatically:
  • car_data.csv                      (301 rows)
  • CAR_DETAILS_FROM_CAR_DEKHO.csv    (4340 rows)
  • Car_details_v3.csv                (8128 rows)
  • car_details_v4.csv                (2059 rows)

Usage:
    python rl_used_car_pricing.py

Requirements:
    pip install numpy pandas matplotlib torch scikit-learn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════
# 1.  DATASET LOADING & UNIFIED PREPROCESSING
# ══════════════════════════════════════════════════════════

def _parse_numeric(series: pd.Series) -> pd.Series:
    """Extract first number from strings like '74 bhp @ 4000 rpm'."""
    return pd.to_numeric(
        series.astype(str).str.extract(r"([\d]+\.?[\d]*)")[0],
        errors="coerce"
    )

def _encode_owner(series: pd.Series) -> pd.Series:
    mapping = {
        "first owner": 0, "first": 0,
        "second owner": 1, "second": 1,
        "third owner": 2, "third": 2,
        "fourth & above owner": 3, "fourth": 3,
        "0": 0, "1": 1, "2": 2, "3": 3,
    }
    return series.astype(str).str.lower().str.strip().map(mapping).fillna(0).astype(int)

def _encode_fuel(series: pd.Series) -> pd.Series:
    mapping = {"petrol": 0, "diesel": 1, "cng": 2, "lpg": 3, "electric": 4}
    return series.astype(str).str.lower().str.strip().map(mapping).fillna(0).astype(int)

def _encode_transmission(series: pd.Series) -> pd.Series:
    return (series.astype(str).str.lower().str.strip() == "automatic").astype(int)

def _encode_seller(series: pd.Series) -> pd.Series:
    mapping = {"dealer": 0, "individual": 1, "trustmark dealer": 2, "corporate": 2}
    return series.astype(str).str.lower().str.strip().map(mapping).fillna(0).astype(int)


def _load_v1(path: str) -> pd.DataFrame:
    """car_data.csv – prices in Lakhs, converted to rupees."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    out = pd.DataFrame()
    out["selling_price"] = pd.to_numeric(df["Selling_Price"], errors="coerce") * 1e5
    out["car_age"]       = 2024 - pd.to_numeric(df["Year"], errors="coerce")
    out["present_price"] = pd.to_numeric(df["Present_Price"], errors="coerce") * 1e5
    out["km_driven"]     = pd.to_numeric(df["Kms_Driven"], errors="coerce")
    out["fuel"]          = _encode_fuel(df["Fuel_Type"])
    out["seller_type"]   = _encode_seller(df["Seller_Type"])
    out["transmission"]  = _encode_transmission(df["Transmission"])
    out["owner"]         = _encode_owner(df["Owner"].astype(str))
    out["mileage"]       = np.nan
    out["engine_cc"]     = np.nan
    out["max_power"]     = np.nan
    return out.dropna(subset=["selling_price", "car_age"])


def _load_v2(path: str) -> pd.DataFrame:
    """CAR_DETAILS_FROM_CAR_DEKHO.csv – prices already in rupees."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    out = pd.DataFrame()
    out["selling_price"] = pd.to_numeric(df["selling_price"], errors="coerce")
    out["car_age"]       = 2024 - pd.to_numeric(df["year"], errors="coerce")
    out["present_price"] = np.nan
    out["km_driven"]     = pd.to_numeric(df["km_driven"], errors="coerce")
    out["fuel"]          = _encode_fuel(df["fuel"])
    out["seller_type"]   = _encode_seller(df["seller_type"])
    out["transmission"]  = _encode_transmission(df["transmission"])
    out["owner"]         = _encode_owner(df["owner"])
    out["mileage"]       = np.nan
    out["engine_cc"]     = np.nan
    out["max_power"]     = np.nan
    return out.dropna(subset=["selling_price", "car_age"])


def _load_v3(path: str) -> pd.DataFrame:
    """Car_details_v3.csv – rich features."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    out = pd.DataFrame()
    out["selling_price"] = pd.to_numeric(df["selling_price"], errors="coerce")
    out["car_age"]       = 2024 - pd.to_numeric(df["year"], errors="coerce")
    out["present_price"] = np.nan
    out["km_driven"]     = pd.to_numeric(df["km_driven"], errors="coerce")
    out["fuel"]          = _encode_fuel(df["fuel"])
    out["seller_type"]   = _encode_seller(df["seller_type"])
    out["transmission"]  = _encode_transmission(df["transmission"])
    out["owner"]         = _encode_owner(df["owner"])
    out["mileage"]       = _parse_numeric(df["mileage"])
    out["engine_cc"]     = _parse_numeric(df["engine"])
    out["max_power"]     = _parse_numeric(df["max_power"])
    return out.dropna(subset=["selling_price", "car_age"])


def _load_v4(path: str) -> pd.DataFrame:
    """car_details_v4.csv – richest features."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    out = pd.DataFrame()
    out["selling_price"] = pd.to_numeric(df["Price"], errors="coerce")
    out["car_age"]       = 2024 - pd.to_numeric(df["Year"], errors="coerce")
    out["present_price"] = np.nan
    out["km_driven"]     = pd.to_numeric(df["Kilometer"], errors="coerce")
    out["fuel"]          = _encode_fuel(df["Fuel Type"])
    out["seller_type"]   = _encode_seller(df["Seller Type"])
    out["transmission"]  = _encode_transmission(df["Transmission"])
    out["owner"]         = _encode_owner(df["Owner"])
    out["mileage"]       = np.nan
    out["engine_cc"]     = _parse_numeric(df["Engine"])
    out["max_power"]     = _parse_numeric(df["Max Power"])
    return out.dropna(subset=["selling_price", "car_age"])


def load_all_datasets(v1, v2, v3, v4) -> pd.DataFrame:
    frames = []
    for path, loader in [(v1, _load_v1), (v2, _load_v2), (v3, _load_v3), (v4, _load_v4)]:
        try:
            df = loader(path)
            frames.append(df)
            print(f"  loaded  {path:<45}  {len(df):>5} rows")
        except FileNotFoundError:
            print(f"  SKIP    {path:<45}  not found")

    if not frames:
        raise RuntimeError("No datasets could be loaded.")

    combined = pd.concat(frames, ignore_index=True)

    # Remove price outliers (keep 1st–99th percentile)
    p1, p99 = combined["selling_price"].quantile([0.01, 0.99])
    combined = combined[(combined["selling_price"] >= p1) &
                        (combined["selling_price"] <= p99)]

    # Fill missing numerics with column median
    for col in ["present_price", "km_driven", "mileage", "engine_cc", "max_power"]:
        combined[col] = combined[col].fillna(combined[col].median())

    return combined.reset_index(drop=True)


# ══════════════════════════════════════════════════════════
# 2.  RL ENVIRONMENT
# ══════════════════════════════════════════════════════════

class CarPricingEnv:
    """
    State  : 9-dim normalised feature vector
    Action : price-bin index (0 … N_BINS-1)
    Reward : -10 * pct_error  +  accuracy bonus
    """
    N_BINS = 50

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.feature_cols = [
            "car_age", "present_price", "km_driven",
            "fuel", "seller_type", "transmission", "owner",
            "engine_cc", "max_power",
        ]
        self.price_col = "selling_price"

        feat_min = self.df[self.feature_cols].min()
        feat_max = self.df[self.feature_cols].max() + 1e-8
        self.norm_features = (
            (self.df[self.feature_cols] - feat_min) / (feat_max - feat_min)
        ).values.astype(np.float32)

        self.min_price = self.df[self.price_col].min()
        self.max_price = self.df[self.price_col].max()
        self.bins = np.linspace(self.min_price, self.max_price, self.N_BINS)

        self.state_size  = len(self.feature_cols)
        self.action_size = self.N_BINS
        self.indices     = np.arange(len(df))

    def reset(self) -> np.ndarray:
        np.random.shuffle(self.indices)
        self.pos = 0
        self.current_idx = self.indices[0]
        return self.norm_features[self.current_idx]

    def step(self, action: int):
        actual    = float(self.df[self.price_col].iloc[self.current_idx])
        suggested = float(self.bins[action])
        pct_err   = abs(suggested - actual) / (actual + 1e-8)

        reward = -pct_err * 10.0
        if pct_err < 0.10:
            reward += 10.0
        elif pct_err < 0.20:
            reward += 5.0
        elif pct_err < 0.30:
            reward += 2.0

        self.pos += 1
        done = (self.pos >= len(self.indices))
        if not done:
            self.current_idx = self.indices[self.pos]
            next_state = self.norm_features[self.current_idx]
        else:
            next_state = np.zeros(self.state_size, dtype=np.float32)

        return next_state, reward, done, {"actual": actual, "suggested": suggested, "pct_error": pct_err}


# ══════════════════════════════════════════════════════════
# 3.  DQN MODEL
# ══════════════════════════════════════════════════════════

class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 256),        nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128),        nn.ReLU(),
            nn.Linear(128, action_size),
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════
# 4.  REPLAY BUFFER
# ══════════════════════════════════════════════════════════

class ReplayBuffer:
    def __init__(self, capacity=20_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, ns, done):
        self.buf.append((s, a, r, ns, done))

    def sample(self, n):
        s, a, r, ns, d = zip(*random.sample(self.buf, n))
        return (np.array(s, np.float32), np.array(a),
                np.array(r, np.float32), np.array(ns, np.float32),
                np.array(d, np.float32))

    def __len__(self):
        return len(self.buf)


# ══════════════════════════════════════════════════════════
# 5.  DQN AGENT
# ══════════════════════════════════════════════════════════

class DQNAgent:
    GAMMA = 0.95; LR = 5e-4; BATCH = 128; TARGET_UPDATE = 10
    EPS_START = 1.0; EPS_MIN = 0.05; EPS_DECAY = 0.997

    def __init__(self, state_size, action_size):
        self.action_size = action_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = DQN(state_size, action_size).to(self.device)
        self.target = DQN(state_size, action_size).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()
        self.opt     = optim.Adam(self.policy.parameters(), lr=self.LR)
        self.memory  = ReplayBuffer()
        self.epsilon = self.EPS_START

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            return self.policy(torch.FloatTensor(state).unsqueeze(0).to(self.device)).argmax(1).item()

    def learn(self):
        if len(self.memory) < self.BATCH:
            return None
        s, a, r, ns, d = self.memory.sample(self.BATCH)
        S  = torch.FloatTensor(s).to(self.device)
        A  = torch.LongTensor(a).unsqueeze(1).to(self.device)
        R  = torch.FloatTensor(r).unsqueeze(1).to(self.device)
        NS = torch.FloatTensor(ns).to(self.device)
        D  = torch.FloatTensor(d).unsqueeze(1).to(self.device)
        q = self.policy(S).gather(1, A)
        with torch.no_grad():
            tgt = R + self.GAMMA * self.target(NS).max(1)[0].unsqueeze(1) * (1 - D)
        loss = nn.SmoothL1Loss()(q, tgt)
        self.opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.opt.step()
        self.epsilon = max(self.EPS_MIN, self.epsilon * self.EPS_DECAY)
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.policy.state_dict())


# ══════════════════════════════════════════════════════════
# 6.  TRAINING
# ══════════════════════════════════════════════════════════

def train(env, agent, n_episodes=150):
    ep_rewards, ep_mae, ep_losses = [], [], []
    print(f"\n{'Episode':>8}  {'Reward':>10}  {'MAE (₹)':>12}  {'Epsilon':>8}")
    print("─" * 48)

    for ep in range(1, n_episodes + 1):
        state = env.reset()
        total_r, errors, losses = 0.0, [], []
        done = False

        while not done:
            a = agent.act(state)
            ns, r, done, info = env.step(a)
            agent.memory.push(state, a, r, ns, done)
            loss = agent.learn()
            if loss: losses.append(loss)
            total_r += r
            errors.append(abs(info["actual"] - info["suggested"]))
            state = ns

        if ep % agent.TARGET_UPDATE == 0:
            agent.sync_target()

        mae = np.mean(errors)
        ep_rewards.append(total_r); ep_mae.append(mae)
        ep_losses.append(np.mean(losses) if losses else 0.0)

        if ep % 10 == 0 or ep == 1:
            print(f"{ep:>8}  {total_r:>10.1f}  {mae:>12,.0f}  {agent.epsilon:>8.3f}")

    return ep_rewards, ep_mae, ep_losses


# ══════════════════════════════════════════════════════════
# 7.  EVALUATION
# ══════════════════════════════════════════════════════════

def evaluate(env, agent, n_samples=300):
    agent.epsilon = 0.0
    state = env.reset()
    actuals, preds = [], []
    done = False

    while not done and len(actuals) < n_samples:
        a = agent.act(state)
        state, _, done, info = env.step(a)
        actuals.append(info["actual"]); preds.append(info["suggested"])

    actuals, preds = np.array(actuals), np.array(preds)
    mae  = np.mean(np.abs(actuals - preds))
    rmse = np.sqrt(np.mean((actuals - preds) ** 2))
    w10  = np.mean(np.abs(actuals - preds) / (actuals + 1e-8) < 0.10) * 100

    print(f"\n{'─'*42}")
    print(f"  Evaluation on {len(actuals)} samples")
    print(f"  MAE         : ₹{mae:,.0f}")
    print(f"  RMSE        : ₹{rmse:,.0f}")
    print(f"  Within ±10% : {w10:.1f}% of predictions")
    print(f"{'─'*42}")
    return actuals, preds


# ══════════════════════════════════════════════════════════
# 8.  VISUALISATION  (6-panel figure)
# ══════════════════════════════════════════════════════════

def plot_results(rewards, mae_history, losses, actuals, preds, n_rows):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        f"RL Used-Car Pricing — DQN  |  {n_rows:,} cars · 4 datasets merged",
        fontsize=13, fontweight="bold"
    )
    w = max(1, len(rewards) // 10)

    def smooth(x): return pd.Series(x).rolling(w).mean()

    # 1 – Reward
    ax = fig.add_subplot(2, 3, 1)
    ax.plot(rewards, color="steelblue", lw=0.8, alpha=0.4)
    ax.plot(smooth(rewards), color="navy", lw=2, label=f"Rolling avg")
    ax.set_title("Episode Reward"); ax.set_xlabel("Episode"); ax.legend(); ax.grid(alpha=0.3)

    # 2 – MAE
    ax = fig.add_subplot(2, 3, 2)
    ax.plot(np.array(mae_history)/1e5, color="darkorange", lw=0.8, alpha=0.4)
    ax.plot(smooth(np.array(mae_history)/1e5), color="red", lw=2, label="Rolling avg")
    ax.set_title("MAE (₹ Lakhs) over Training"); ax.set_xlabel("Episode")
    ax.set_ylabel("MAE (₹L)"); ax.legend(); ax.grid(alpha=0.3)

    # 3 – Loss
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(losses, color="green", lw=0.8, alpha=0.4)
    ax.plot(smooth(losses), color="darkgreen", lw=2, label="Rolling avg")
    ax.set_title("Training Loss (Huber)"); ax.set_xlabel("Episode"); ax.legend(); ax.grid(alpha=0.3)

    # 4 – Actual vs Predicted
    ax = fig.add_subplot(2, 3, 4)
    ax.scatter(actuals/1e5, preds/1e5, alpha=0.3, s=15, color="purple", edgecolors="none")
    lim = [min(actuals.min(), preds.min())/1e5, max(actuals.max(), preds.max())/1e5]
    ax.plot(lim, lim, "r--", lw=1.5, label="Perfect")
    ax.set_title("Actual vs Predicted (₹ Lakhs)")
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.legend(); ax.grid(alpha=0.3)

    # 5 – Error distribution
    ax = fig.add_subplot(2, 3, 5)
    pct_err = np.abs(actuals - preds) / (actuals + 1e-8) * 100
    ax.hist(pct_err, bins=40, color="teal", edgecolor="white", alpha=0.8)
    ax.axvline(10, color="red", lw=1.5, linestyle="--", label="10%")
    ax.axvline(20, color="orange", lw=1.5, linestyle="--", label="20%")
    ax.set_title("% Price Error Distribution"); ax.legend(); ax.grid(alpha=0.3)

    # 6 – Epsilon decay
    ax = fig.add_subplot(2, 3, 6)
    eps_vals = [max(0.05, 1.0 * (0.997 ** i)) for i in range(len(rewards))]
    ax.plot(eps_vals, color="crimson", lw=2)
    ax.set_title("Epsilon Decay"); ax.set_xlabel("Episode"); ax.set_ylabel("Epsilon"); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("rl_results.png", dpi=150)
    plt.show()
    print("Plot saved -> rl_results.png")


# ══════════════════════════════════════════════════════════
# 9.  MAIN
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 58)
    print("  RL Used-Car Price Prediction  (DQN) — 4 Datasets")
    print("=" * 58)
    print("\nLoading & merging datasets …")

    df = load_all_datasets(
        v1="car data.csv",
        v2="CAR DETAILS FROM CAR DEKHO.csv",
        v3="Car details v3.csv",
        v4="car details v4.csv",
    )

    print(f"\nMerged total  : {len(df):,} rows")
    print(f"Price range   : ₹{df['selling_price'].min():,.0f}  –  ₹{df['selling_price'].max():,.0f}\n")

    env   = CarPricingEnv(df)
    agent = DQNAgent(env.state_size, env.action_size)
    print(f"State dims    : {env.state_size}   |   Action bins : {env.action_size}")
    print(f"Device        : {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}\n")

    N_EP = 150
    print(f"Training for {N_EP} episodes …")
    rewards, mae_hist, losses = train(env, agent, n_episodes=N_EP)

    actuals, preds = evaluate(env, agent)

    torch.save(agent.policy.state_dict(), "dqn_car_pricing.pth")
    print("Model saved   -> dqn_car_pricing.pth")

    plot_results(rewards, mae_hist, losses, actuals, preds, len(df))
