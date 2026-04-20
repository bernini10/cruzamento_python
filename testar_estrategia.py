"""
Teste rápido de uma estratégia específica com análise detalhada.
Uso: python3 testar_estrategia.py
"""
import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = '/root/lab_tecnico/data/ohlcv'
CAPITAL  = 10_000
TAXA     = 0.0006

df_15m = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_15m.parquet')['2020-01-01':'2025-12-31'].copy()
df_1h  = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_1h.parquet')['2020-01-01':'2025-12-31'].copy()

ANOS = (df_15m.index[-1] - df_15m.index[0]).days / 365.25

# ── Indicadores ──────────────────────────────────────────────────────────────
def calc_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig  = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig

# ── ESTRATÉGIA DE TESTE — edite aqui ──────────────────────────────────────────
# Exemplo: RSI 1h tendência + RSI 15m pullback
rsi_1h = calc_rsi(df_1h['close'], 14).reindex(df_15m.index, method='ffill')
rsi_15 = calc_rsi(df_15m['close'], 9)
ema50_1h = df_1h['close'].ewm(span=50, adjust=False).mean().reindex(df_15m.index, method='ffill')

LONG_ENTRY  = (rsi_1h > 50) & (rsi_15 < 40) & (rsi_15 > rsi_15.shift(1))
LONG_EXIT   = (rsi_15 > 65) | (rsi_1h < 45)
SHORT_ENTRY = (rsi_1h < 50) & (rsi_15 > 60) & (rsi_15 < rsi_15.shift(1))
SHORT_EXIT  = (rsi_15 < 35) | (rsi_1h > 55)
NOME = "MTF_RSI_1h15m_p9"
# ──────────────────────────────────────────────────────────────────────────────

pf = vbt.Portfolio.from_signals(
    close=df_15m['close'],
    entries=LONG_ENTRY,
    exits=LONG_EXIT,
    short_entries=SHORT_ENTRY,
    short_exits=SHORT_EXIT,
    init_cash=CAPITAL,
    fees=TAXA,
    freq='15T'
)

stats = pf.stats()
trades_df = pf.trades.records_readable
ganhos = trades_df[trades_df['PnL'] > 0]['PnL'].sum()
perdas = abs(trades_df[trades_df['PnL'] < 0]['PnL'].sum())
pf_val = ganhos / perdas if perdas > 0 else 999
n = int(stats['Total Trades'])

print("="*60)
print(f"ESTRATÉGIA: {NOME}")
print("="*60)
print(f"  Trades        : {n}")
print(f"  Trades/dia    : {n / (ANOS*365):.2f}")
print(f"  Win Rate      : {stats['Win Rate [%]']:.1f}%")
print(f"  Profit Factor : {pf_val:.3f}")
print(f"  Retorno Total : {stats['Total Return [%]']:.2f}%")
print(f"  Sharpe Ratio  : {stats['Sharpe Ratio']:.3f}")
print(f"  Max Drawdown  : {stats['Max Drawdown [%]']:.2f}%")
print(f"  Saldo Final   : ${CAPITAL + stats['Total Return [%]']/100*CAPITAL:,.2f}")

# Por ano
print("\nPor ano:")
trades_df['Year'] = pd.to_datetime(trades_df['Exit Timestamp']).dt.year
for yr, g in trades_df.groupby('Year'):
    wr = (g['PnL'] > 0).mean() * 100
    print(f"  {yr}: {len(g):>5} trades | WR {wr:.1f}% | PnL ${g['PnL'].sum():.2f}")

# Salvar trades
out = f'/root/lab_tecnico/resultados/trades_{NOME}.csv'
trades_df.to_csv(out, index=False)
print(f"\nTrades salvos em: {out}")
