"""
ANÁLISE ANUAL — Cruzamento Mágico com melhor configuração encontrada
Verifica consistência da estratégia ano a ano (2020-2025)

Melhor config: EMA 3/13 | ADX 15 | RSI 65/35 | ST ATR5×2.5 | BTCD 3/10 | FR peso=1.5 thr=0.1
"""

import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
# PARÂMETROS OTIMIZADOS
# ═══════════════════════════════════════════════════════════════════════════
EMA_SHORT              = 3
EMA_LONG               = 13
ADX_THRESHOLD          = 15
ADX_LEN, DI_LEN        = 14, 10
RSI_OVERBOUGHT         = 65
RSI_OVERSOLD           = 35
RSI_PERIOD             = 14
BTC_ATR_PERIOD         = 5
BTC_ATR_MULTIPLIER     = 2.5
BTCD_EMA_SHORT         = 3
BTCD_EMA_LONG          = 10
USE_FORCA_RELATIVA     = True
FR_PESO                = 1.5
FR_THRESHOLD           = 0.1
CLOSE_ON_MISALIGNMENT  = False

CAPITAL = 10_000
TAXA    = 0.0005
DATA_DIR = '/root/lab_tecnico/data/ohlcv'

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

def calc_rsi(close, p=14):
    d = close.diff()
    return 100 - 100 / (1 + calc_rma(d.clip(lower=0), p) / calc_rma((-d).clip(lower=0), p).replace(0, np.nan))

def calc_atr(df, p=14):
    h, l, c = df['high'], df['low'], df['close']
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return calc_rma(tr, p)

def calc_supertrend(df, mult=2.0, p=10):
    atr = calc_atr(df, p)
    hl2 = (df['high'] + df['low']) / 2
    bu, bl = (hl2 + mult*atr).values, (hl2 - mult*atr).values
    cls = df['close'].values
    n = len(cls)
    fu, fl = np.full(n, np.nan), np.full(n, np.nan)
    dire = np.zeros(n, dtype=int)
    st   = np.full(n, np.nan)
    for i in range(1, n):
        fu[i] = bu[i] if (np.isnan(fu[i-1]) or bu[i] < fu[i-1] or cls[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = bl[i] if (np.isnan(fl[i-1]) or bl[i] > fl[i-1] or cls[i-1] < fl[i-1]) else fl[i-1]
        prev = dire[i-1] if dire[i-1] != 0 else -1
        if np.isnan(st[i-1]): dire[i] = -1
        elif prev == 1: dire[i] = -1 if cls[i] > fu[i] else 1
        else: dire[i] = 1 if cls[i] < fl[i] else -1
        st[i] = fl[i] if dire[i] == -1 else fu[i]
    return pd.Series(st, index=df.index), pd.Series(dire, index=df.index)

def calc_adx_dmi(df, di_len=10, adx_len=14):
    h, l = df['high'], df['low']
    up, down = h.diff(), l.shift(1) - l
    plus_dm  = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = calc_atr(df, di_len)
    plus_di  = 100 * calc_rma(plus_dm,  di_len) / atr.replace(0, np.nan)
    minus_di = 100 * calc_rma(minus_dm, di_len) / atr.replace(0, np.nan)
    dx  = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = calc_rma(dx, adx_len)
    return plus_di, minus_di, adx

def gerar_sinais(df_asset, df_btc, btcd_series):
    close = df_asset['close']

    _, btc_dir = calc_supertrend(df_btc, BTC_ATR_MULTIPLIER, BTC_ATR_PERIOD)
    btc_dir_a   = btc_dir.reindex(df_asset.index, method='ffill')
    b_btc_bull  = (btc_dir_a == -1)
    b_btc_bear  = (btc_dir_a ==  1)

    _, _, adx_val     = calc_adx_dmi(df_asset, DI_LEN, ADX_LEN)
    adx_trending      = adx_val > ADX_THRESHOLD

    ema_s = close.ewm(span=EMA_SHORT, adjust=False).mean()
    ema_l = close.ewm(span=EMA_LONG,  adjust=False).mean()
    cross_up   = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
    cross_down = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

    btcd = btcd_series.reindex(df_asset.index, method='ffill')
    btcd_ema_s  = btcd.ewm(span=BTCD_EMA_SHORT, adjust=False).mean()
    btcd_ema_l  = btcd.ewm(span=BTCD_EMA_LONG,  adjust=False).mean()
    var_btcd_30 = btcd.pct_change(30) * 100
    dom_long    = (btcd_ema_s < btcd_ema_l) & (var_btcd_30 < 0.1)
    dom_short   = (btcd_ema_s > btcd_ema_l) & (var_btcd_30 > -0.1)

    btc_cl_a = df_btc['close'].reindex(df_asset.index, method='ffill')
    var_btc_30 = btc_cl_a.pct_change(30) * 100
    forca_rel  = var_btc_30 - (var_btcd_30 * FR_PESO)
    fr_pos = forca_rel >  FR_THRESHOLD
    fr_neg = forca_rel < -FR_THRESHOLD

    atr_a     = calc_atr(df_asset, 14)
    vol_a     = (atr_a / close) * 100
    corr_btc  = close.rolling(20).corr(btc_cl_a)
    vol_score = pd.Series(np.where(vol_a<=1.5, 95, np.where(vol_a<=3.0, 75, np.where(vol_a<=4.5, 60, np.where(vol_a<=6.75, 40, 20)))), index=df_asset.index)
    corr_score= pd.Series(np.where(corr_btc>=0.8, 100, np.where(corr_btc>=0.6, 70, 40)), index=df_asset.index)
    tier_ok   = ((vol_score*0.7) + (corr_score*0.3)) >= 50

    trend_bull = b_btc_bull & dom_long  & fr_pos
    trend_bear = b_btc_bear & dom_short & fr_neg

    entries       = adx_trending & cross_up   & trend_bull & tier_ok
    short_entries = adx_trending & cross_down & trend_bear & tier_ok

    rsi_v = calc_rsi(close, RSI_PERIOD)
    ex_l  = (rsi_v.shift(1) >= RSI_OVERBOUGHT) & (rsi_v < RSI_OVERBOUGHT)
    ex_s  = (rsi_v.shift(1) <= RSI_OVERSOLD)   & (rsi_v > RSI_OVERSOLD)

    return entries, ex_l, short_entries, ex_s


# ═══════════════════════════════════════════════════════════════════════════
# ANÁLISE
# ═══════════════════════════════════════════════════════════════════════════
def analisar_ativo(symbol, fname, df_btc, btcd):
    try:
        df = pd.read_parquet(f'{DATA_DIR}/{fname}')['2020-01-01':'2026-04-11'].copy()
    except FileNotFoundError:
        print(f"  Arquivo não encontrado: {fname}")
        return None, None

    entries, ex_l, short_entries, ex_s = gerar_sinais(df, df_btc, btcd)

    pf = vbt.Portfolio.from_signals(
        close=df['close'],
        entries=entries, exits=ex_l,
        short_entries=short_entries, short_exits=ex_s,
        init_cash=CAPITAL, fees=TAXA, freq='30T'
    )

    trec = pf.trades.records_readable
    if len(trec) == 0:
        print(f"  {symbol}: 0 trades")
        return None, None

    trec['Year'] = pd.to_datetime(trec['Exit Timestamp']).dt.year
    stats = pf.stats()
    total_wr  = float(stats.get('Win Rate [%]', 0))
    total_ret = float(stats.get('Total Return [%]', 0))
    total_dd  = float(stats.get('Max Drawdown [%]', 0))
    total_sh  = float(stats.get('Sharpe Ratio', 0))
    total_n   = int(stats.get('Total Trades', 0))
    g = trec[trec['PnL']>0]['PnL'].sum()
    l = abs(trec[trec['PnL']<0]['PnL'].sum())
    total_pf  = round(g/l, 3) if l > 0 else 999

    print(f"\n{'═'*70}")
    print(f"  {symbol}  — Total: {total_n} trades | WR {total_wr:.1f}% | PF {total_pf:.3f} | Sharpe {total_sh:.3f} | DD {total_dd:.1f}%")
    print(f"{'─'*70}")
    print(f"  {'Ano':<6} {'Trades':>7} {'T/dia':>6} {'WR%':>7} {'PF':>7} {'PnL $':>10} {'Ret%':>8}")
    print(f"{'─'*70}")

    rows = []
    for yr, g_yr in trec.groupby('Year'):
        n_yr  = len(g_yr)
        # trades por dia neste ano
        dias  = 366 if yr % 4 == 0 else 365
        if yr == 2026:
            dias = (pd.Timestamp('2026-04-11') - pd.Timestamp('2026-01-01')).days
        tpd   = n_yr / dias
        wr_yr = (g_yr['PnL'] > 0).mean() * 100
        gs    = g_yr[g_yr['PnL'] > 0]['PnL'].sum()
        ls    = abs(g_yr[g_yr['PnL'] < 0]['PnL'].sum())
        pf_yr = round(gs/ls, 3) if ls > 0 else 999
        pnl   = g_yr['PnL'].sum()

        # Retorno % anual (simples, sobre capital inicial)
        ret_yr = (pnl / CAPITAL) * 100

        status = "✅" if wr_yr >= 50 and pf_yr >= 1.10 else "⚠️ " if wr_yr >= 45 or pf_yr >= 0.90 else "❌"
        print(f"  {status} {yr}  {n_yr:>7}  {tpd:>5.2f}  {wr_yr:>6.1f}%  {pf_yr:>6.3f}  ${pnl:>9.2f}  {ret_yr:>7.1f}%")
        rows.append({'symbol': symbol, 'year': yr, 'trades': n_yr, 'tpd': round(tpd,3),
                     'wr': round(wr_yr,1), 'pf': pf_yr, 'pnl': round(pnl,2), 'ret_pct': round(ret_yr,1)})

    print(f"{'─'*70}")
    # Anos positivos
    anos_pos = sum(1 for r in rows if r['pnl'] > 0)
    anos_tot = len(rows)
    print(f"  Anos lucrativos: {anos_pos}/{anos_tot}")

    return rows, trec


if __name__ == '__main__':
    print("="*70)
    print("  ANÁLISE ANUAL — CRUZAMENTO MÁGICO (config otimizada com BTCD real)")
    print("="*70)
    print(f"  EMA {EMA_SHORT}/{EMA_LONG} | ADX {ADX_THRESHOLD} | RSI {RSI_OVERBOUGHT}/{RSI_OVERSOLD}")
    print(f"  SuperTrend ATR{BTC_ATR_PERIOD}×{BTC_ATR_MULTIPLIER} | BTCD EMA {BTCD_EMA_SHORT}/{BTCD_EMA_LONG}")
    print(f"  Força Relativa: peso={FR_PESO} thr={FR_THRESHOLD} | Misalign exit: {CLOSE_ON_MISALIGNMENT}")

    df_btc = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_30m.parquet')['2020-01-01':'2026-04-11'].copy()
    btcd   = pd.read_parquet('/root/lab_tecnico/data/BTCD_real_30m.parquet')['close']['2020-01-01':'2026-04-11']

    todos_rows = []
    for symbol, fname in ATIVOS:
        rows, _ = analisar_ativo(symbol, fname, df_btc, btcd)
        if rows:
            todos_rows.extend(rows)

    # ── Tabela consolidada por ano ────────────────────────────────────────
    if todos_rows:
        df_anual = pd.DataFrame(todos_rows)
        out = '/root/lab_tecnico/resultados/analise_anual.csv'
        df_anual.to_csv(out, index=False)

        print(f"\n{'═'*70}")
        print("  CONSOLIDADO — Média dos ativos por ano (excl. DOGE)")
        print(f"{'─'*70}")
        print(f"  {'Ano':<6} {'Ativos':>7} {'WR méd':>8} {'PF méd':>7} {'PnL tot':>11} {'Anos +:':>4}")
        print(f"{'─'*70}")

        for yr, g in df_anual.groupby('year'):
            print(f"  {yr}  {len(g):>7}  {g['wr'].mean():>7.1f}%  {g['pf'].mean():>6.3f}  ${g['pnl'].sum():>10.2f}  {(g['pnl']>0).sum()}/{len(g)}")

        print(f"\n  CSV salvo em: {out}")

    print("\n" + "="*70)
    print("  ANÁLISE ANUAL CONCLUÍDA")
    print("="*70)
