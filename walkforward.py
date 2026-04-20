"""
WALK-FORWARD VALIDATION — Cruzamento Mágico
Treino: 2020-01-01 → 2023-12-31
Teste : 2024-01-01 → 2026-04-11

Objetivo: verificar se a estratégia otimizada em dados históricos
mantém performance em dados "fora da amostra" (out-of-sample).
"""

import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
# PARÂMETROS OTIMIZADOS (encontrados com dados 2020-2026)
# ═══════════════════════════════════════════════════════════════════════════
EMA_SHORT             = 3
EMA_LONG              = 13
ADX_THRESHOLD         = 15
ADX_LEN, DI_LEN       = 14, 10
RSI_OVERBOUGHT        = 65
RSI_OVERSOLD          = 35
RSI_PERIOD            = 14
BTC_ATR_PERIOD        = 5
BTC_ATR_MULTIPLIER    = 2.5
BTCD_EMA_SHORT        = 3
BTCD_EMA_LONG         = 10
FR_PESO               = 1.5
FR_THRESHOLD          = 0.1
CLOSE_ON_MISALIGNMENT = False

CAPITAL  = 10_000
TAXA     = 0.0005
DATA_DIR = '/root/lab_tecnico/data/ohlcv'

TRAIN_START = '2020-01-01'
TRAIN_END   = '2023-12-31'
TEST_START  = '2024-01-01'
TEST_END    = '2026-04-11'

ATIVOS = [
    ('ETH_USDT',  'ETH_USDT_30m.parquet'),
    ('XRP_USDT',  'XRP_USDT_30m.parquet'),
    ('ADA_USDT',  'ADA_USDT_30m.parquet'),
    ('LINK_USDT', 'LINK_USDT_30m.parquet'),
    ('LTC_USDT',  'LTC_USDT_30m.parquet'),
    ('BNB_USDT',  'BNB_USDT_30m.parquet'),
    ('SOL_USDT',  'SOL_USDT_30m.parquet'),
    ('DOT_USDT',  'DOT_USDT_30m.parquet'),
    ('BCH_USDT',  'BCH_USDT_30m.parquet'),
]

# ═══════════════════════════════════════════════════════════════════════════
# INDICADORES
# ═══════════════════════════════════════════════════════════════════════════
def calc_rma(s, p):
    return s.ewm(alpha=1/p, adjust=False).mean()

def calc_atr(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return calc_rma(tr, p)

def calc_rsi(close, p=14):
    d = close.diff()
    return 100 - 100 / (1 + calc_rma(d.clip(lower=0), p) / calc_rma((-d).clip(lower=0), p).replace(0, np.nan))

def calc_supertrend(df, mult=2.0, p=10):
    atr = calc_atr(df, p)
    hl2 = (df['high'] + df['low']) / 2
    bu, bl = (hl2 + mult*atr).values, (hl2 - mult*atr).values
    cls = df['close'].values
    n = len(cls)
    fu, fl = np.full(n, np.nan), np.full(n, np.nan)
    dire, st = np.zeros(n, dtype=int), np.full(n, np.nan)
    for i in range(1, n):
        fu[i] = bu[i] if (np.isnan(fu[i-1]) or bu[i] < fu[i-1] or cls[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = bl[i] if (np.isnan(fl[i-1]) or bl[i] > fl[i-1] or cls[i-1] < fl[i-1]) else fl[i-1]
        prev = dire[i-1] if dire[i-1] != 0 else -1
        if np.isnan(st[i-1]): dire[i] = -1
        elif prev == 1: dire[i] = -1 if cls[i] > fu[i] else 1
        else: dire[i] = 1 if cls[i] < fl[i] else -1
        st[i] = fl[i] if dire[i] == -1 else fu[i]
    return pd.Series(st, index=df.index), pd.Series(dire, index=df.index)

def calc_adx(df, di_len=10, adx_len=14):
    h, l = df['high'], df['low']
    up, down = h.diff(), l.shift(1) - l
    plus_dm  = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = calc_atr(df, di_len)
    plus_di  = 100 * calc_rma(plus_dm,  di_len) / atr.replace(0, np.nan)
    minus_di = 100 * calc_rma(minus_dm, di_len) / atr.replace(0, np.nan)
    dx  = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return calc_rma(dx, adx_len)

def gerar_sinais(df_asset, df_btc, btcd_series):
    close = df_asset['close']

    _, btc_dir  = calc_supertrend(df_btc, BTC_ATR_MULTIPLIER, BTC_ATR_PERIOD)
    btc_dir_a   = btc_dir.reindex(df_asset.index, method='ffill')

    adx_val     = calc_adx(df_asset, DI_LEN, ADX_LEN)
    adx_ok      = adx_val > ADX_THRESHOLD

    ema_s = close.ewm(span=EMA_SHORT, adjust=False).mean()
    ema_l = close.ewm(span=EMA_LONG,  adjust=False).mean()
    cross_up   = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
    cross_down = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

    btcd        = btcd_series.reindex(df_asset.index, method='ffill')
    be_s        = btcd.ewm(span=BTCD_EMA_SHORT, adjust=False).mean()
    be_l        = btcd.ewm(span=BTCD_EMA_LONG,  adjust=False).mean()
    var_btcd_30 = btcd.pct_change(30) * 100
    dom_long    = (be_s < be_l) & (var_btcd_30 < 0.1)
    dom_short   = (be_s > be_l) & (var_btcd_30 > -0.1)

    btc_cl_a   = df_btc['close'].reindex(df_asset.index, method='ffill')
    var_btc_30 = btc_cl_a.pct_change(30) * 100
    forca_rel  = var_btc_30 - (var_btcd_30 * FR_PESO)
    fr_pos = forca_rel >  FR_THRESHOLD
    fr_neg = forca_rel < -FR_THRESHOLD

    atr_a     = calc_atr(df_asset, 14)
    vol_a     = (atr_a / close) * 100
    corr_btc  = close.rolling(20).corr(btc_cl_a)
    vol_score = pd.Series(np.where(vol_a<=1.5, 95, np.where(vol_a<=3.0, 75,
                np.where(vol_a<=4.5, 60, np.where(vol_a<=6.75, 40, 20)))), index=df_asset.index)
    corr_score= pd.Series(np.where(corr_btc>=0.8, 100, np.where(corr_btc>=0.6, 70, 40)), index=df_asset.index)
    tier_ok   = ((vol_score*0.7) + (corr_score*0.3)) >= 50

    trend_bull = (btc_dir_a == -1) & dom_long  & fr_pos
    trend_bear = (btc_dir_a ==  1) & dom_short & fr_neg

    entries       = adx_ok & cross_up   & trend_bull & tier_ok
    short_entries = adx_ok & cross_down & trend_bear & tier_ok

    rsi_v = calc_rsi(close, RSI_PERIOD)
    ex_l  = (rsi_v.shift(1) >= RSI_OVERBOUGHT) & (rsi_v < RSI_OVERBOUGHT)
    ex_s  = (rsi_v.shift(1) <= RSI_OVERSOLD)   & (rsi_v > RSI_OVERSOLD)

    return entries, ex_l, short_entries, ex_s


def run_period(symbol, fname, df_btc_full, btcd_full, start, end, label):
    try:
        df = pd.read_parquet(f'{DATA_DIR}/{fname}')[start:end].copy()
    except Exception:
        return None

    df_btc = df_btc_full[start:end]
    btcd   = btcd_full[start:end]

    if len(df) < 500:
        return None

    ent, ex_l, s_ent, ex_s = gerar_sinais(df, df_btc, btcd)

    pf = vbt.Portfolio.from_signals(
        close=df['close'],
        entries=ent, exits=ex_l,
        short_entries=s_ent, short_exits=ex_s,
        init_cash=CAPITAL, fees=TAXA, freq='30T'
    )
    stats = pf.stats()
    n     = int(stats.get('Total Trades', 0))
    if n == 0:
        return None

    anos  = (df.index[-1] - df.index[0]).days / 365.25
    wr    = float(stats.get('Win Rate [%]', 0))
    ret   = float(stats.get('Total Return [%]', 0))
    sh    = float(stats.get('Sharpe Ratio', 0))
    dd    = float(stats.get('Max Drawdown [%]', 0))
    try:
        tr = pf.trades.records_readable
        g  = tr[tr['PnL']>0]['PnL'].sum()
        l  = abs(tr[tr['PnL']<0]['PnL'].sum())
        pf_val = round(g/l, 3) if l > 0 else 999
    except:
        pf_val = 0.0

    return {
        'symbol': symbol, 'period': label, 'trades': n,
        'tpd': round(n/(anos*365), 2),
        'wr': round(wr, 1), 'pf': pf_val,
        'ret': round(ret, 2), 'dd': round(dd, 2), 'sharpe': round(sh, 3)
    }


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("="*80)
    print("  WALK-FORWARD VALIDATION — CRUZAMENTO MÁGICO")
    print(f"  IN-SAMPLE  (treino) : {TRAIN_START} → {TRAIN_END}")
    print(f"  OUT-OF-SAMPLE (teste): {TEST_START} → {TEST_END}")
    print("="*80)

    df_btc_full = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_30m.parquet')['2020-01-01':'2026-04-11']
    btcd_full   = pd.read_parquet('/root/lab_tecnico/data/BTCD_real_30m.parquet')['close']['2020-01-01':'2026-04-11']

    resultados_is  = []
    resultados_oos = []

    for symbol, fname in ATIVOS:
        r_is  = run_period(symbol, fname, df_btc_full, btcd_full, TRAIN_START, TRAIN_END, 'IN-SAMPLE')
        r_oos = run_period(symbol, fname, df_btc_full, btcd_full, TEST_START,  TEST_END,  'OUT-OF-SAMPLE')
        if r_is:
            resultados_is.append(r_is)
        if r_oos:
            resultados_oos.append(r_oos)

    # ── Tabela comparativa ────────────────────────────────────────────────
    header = f"  {'Ativo':<12} {'Trades':>7} {'T/dia':>6} {'WR%':>7} {'PF':>7} {'Ret%':>10} {'DD%':>8} {'Sharpe':>8}"
    sep    = "─"*70

    print(f"\n{'═'*70}")
    print(f"  IN-SAMPLE  ({TRAIN_START} → {TRAIN_END})  — 4 anos")
    print(sep)
    print(header)
    print(sep)
    for r in resultados_is:
        ok = "✅" if r['wr']>=50 and r['pf']>=1.10 else "  "
        print(f"  {ok} {r['symbol']:<10} {r['trades']:>7} {r['tpd']:>6.2f} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['ret']:>9.2f}% {r['dd']:>7.2f}% {r['sharpe']:>7.3f}")
    if resultados_is:
        df_is = pd.DataFrame(resultados_is)
        print(sep)
        print(f"  MÉDIA      {'':>7} {'':>6} {df_is['wr'].mean():>6.1f}% {df_is['pf'].mean():>7.3f} {df_is['ret'].mean():>9.2f}% {df_is['dd'].mean():>7.2f}% {df_is['sharpe'].mean():>7.3f}")
        aprovados_is = len(df_is[(df_is['wr']>=50) & (df_is['pf']>=1.10)])
        print(f"  Aprovados (WR≥50% + PF≥1.10): {aprovados_is}/{len(df_is)}")

    print(f"\n{'═'*70}")
    print(f"  OUT-OF-SAMPLE  ({TEST_START} → {TEST_END})  — ~2.3 anos")
    print(sep)
    print(header)
    print(sep)
    for r in resultados_oos:
        ok = "✅" if r['wr']>=50 and r['pf']>=1.10 else "  "
        print(f"  {ok} {r['symbol']:<10} {r['trades']:>7} {r['tpd']:>6.2f} {r['wr']:>6.1f}% {r['pf']:>7.3f} {r['ret']:>9.2f}% {r['dd']:>7.2f}% {r['sharpe']:>7.3f}")
    if resultados_oos:
        df_oos = pd.DataFrame(resultados_oos)
        print(sep)
        print(f"  MÉDIA      {'':>7} {'':>6} {df_oos['wr'].mean():>6.1f}% {df_oos['pf'].mean():>7.3f} {df_oos['ret'].mean():>9.2f}% {df_oos['dd'].mean():>7.2f}% {df_oos['sharpe'].mean():>7.3f}")
        aprovados_oos = len(df_oos[(df_oos['wr']>=50) & (df_oos['pf']>=1.10)])
        print(f"  Aprovados (WR≥50% + PF≥1.10): {aprovados_oos}/{len(df_oos)}")

    # ── Degradação ────────────────────────────────────────────────────────
    if resultados_is and resultados_oos:
        print(f"\n{'═'*70}")
        print("  DEGRADAÇÃO IS → OOS (por ativo)")
        print(sep)
        print(f"  {'Ativo':<12} {'WR IS':>7} {'WR OOS':>8} {'ΔWR':>7} | {'PF IS':>7} {'PF OOS':>8} {'ΔPF':>7}")
        print(sep)
        dict_is  = {r['symbol']: r for r in resultados_is}
        dict_oos = {r['symbol']: r for r in resultados_oos}
        deltas_wr, deltas_pf = [], []
        for sym in dict_is:
            if sym in dict_oos:
                ri, ro = dict_is[sym], dict_oos[sym]
                dwr = ro['wr'] - ri['wr']
                dpf = ro['pf'] - ri['pf']
                deltas_wr.append(dwr)
                deltas_pf.append(dpf)
                arrow_wr = "↑" if dwr >= 0 else "↓"
                arrow_pf = "↑" if dpf >= 0 else "↓"
                print(f"  {sym:<12} {ri['wr']:>6.1f}%  {ro['wr']:>6.1f}%  {arrow_wr}{abs(dwr):>5.1f}pp | {ri['pf']:>7.3f}  {ro['pf']:>7.3f}  {arrow_pf}{abs(dpf):>5.3f}")
        if deltas_wr:
            print(sep)
            print(f"  MÉDIA DEGRADAÇÃO:  WR {sum(deltas_wr)/len(deltas_wr):+.1f}pp | PF {sum(deltas_pf)/len(deltas_pf):+.3f}")

    # ── Salvar CSV ────────────────────────────────────────────────────────
    todos = resultados_is + resultados_oos
    if todos:
        df_out = pd.DataFrame(todos)
        out = '/root/lab_tecnico/resultados/walkforward.csv'
        df_out.to_csv(out, index=False)
        print(f"\n  CSV salvo em: {out}")

    print("\n" + "="*80)
    print("  WALK-FORWARD CONCLUÍDO")
    print("="*80)
