# =========================================
# EUR 환전 최적화 AI 시스템 (Full Version)
# =========================================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
import yfinance as yf
import streamlit as st

# =========================================
# 1. 데이터 로드 (자동 업데이트)
# =========================================
def load_exchange_data():
    df = yf.download("EURKRW=X",
                     start="2024-04-15",
                     end=datetime.today().strftime('%Y-%m-%d'))

    df = df[['Close']].rename(columns={'Close': 'Rate'})
    df = df.dropna()
    df.reset_index(inplace=True)
    return df

# =========================================
# 2. LSTM 모델
# =========================================
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# =========================================
# 3. 데이터 전처리
# =========================================
def prepare_data(data, window=30):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(len(scaled) - window):
        X.append(scaled[i:i+window])
        y.append(scaled[i+window])

    return np.array(X), np.array(y), scaler

# =========================================
# 4. 모델 학습
# =========================================
def train_model(X, y):
    model = LSTMModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    for epoch in range(20):
        pred = model(X_t)
        loss = criterion(pred, y_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model

# =========================================
# 5. 미래 예측
# =========================================
def predict_future(model, data, scaler, days=7, window=30):
    model.eval()
    seq = data[-window:].copy()
    preds = []

    for _ in range(days):
        x = torch.tensor(seq.reshape(1, window, 1), dtype=torch.float32)
        pred = model(x).detach().numpy()[0][0]
        preds.append(pred)
        seq = np.append(seq[1:], pred)

    return scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()

# =========================================
# 6. Monte Carlo 시뮬레이션
# =========================================
def monte_carlo_simulation(current_rate, days=30, simulations=1000):
    results = []

    for _ in range(simulations):
        price = current_rate
        path = []

        for _ in range(days):
            shock = np.random.normal(0, 0.005)
            price *= (1 + shock)
            path.append(price)

        results.append(path)

    return np.array(results)

# =========================================
# 7. 확률 기반 전략
# =========================================
def decide_exchange(today_rate, mc_paths, remaining_eur, days_left):

    base = remaining_eur / days_left
    future_end = mc_paths[:, -1]

    prob_up = np.mean(future_end > today_rate)
    expected_diff = np.mean(future_end - today_rate)

    if prob_up > 0.7:
        weight = 1.8
    elif prob_up > 0.55:
        weight = 1.3
    elif prob_up < 0.3:
        weight = 0.6
    else:
        weight = 1.0

    if expected_diff > 10:
        weight *= 0.7
    elif expected_diff < -10:
        weight *= 1.3

    buy = base * weight
    buy = max(buy, base * 0.5)
    buy = min(buy, remaining_eur)

    return buy, prob_up, expected_diff

# =========================================
# 8. Streamlit 앱
# =========================================
def run_app():

    st.title("💶 EUR 환전 최적화 AI")

    remaining_eur = st.number_input("남은 EUR", value=6000)
    target_date = st.date_input("목표 날짜", datetime(2026, 6, 15))

    if st.button("분석 실행"):

        df = load_exchange_data()
        data = df['Rate'].values.reshape(-1,1)

        X, y, scaler = prepare_data(data)
        model = train_model(X, y)

        scaled = scaler.transform(data)
        preds = predict_future(model, scaled, scaler)

        today_rate = data[-1][0]
        mc_paths = monte_carlo_simulation(today_rate)

        days_left = (target_date - datetime.today().date()).days

        buy, prob_up, expected_diff = decide_exchange(
            today_rate, mc_paths, remaining_eur, days_left
        )

        # =========================
        # 출력
        # =========================
        st.subheader("📊 결과")

        st.write(f"현재 환율: {today_rate:.2f} KRW/EUR")
        st.write(f"예측 평균 환율: {preds.mean():.2f}")
        st.write(f"상승 확률: {prob_up:.2%}")
        st.write(f"기대 변화: {expected_diff:.2f}")
        st.write(f"👉 오늘 환전 추천: {buy:.2f} EUR")

        st.line_chart(df.set_index('Date')['Rate'])

# =========================================
# 실행
# =========================================
if __name__ == "__main__":
    run_app()