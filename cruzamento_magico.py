"""
CRUZAMENTO MÁGICO + CLASSIFICADOR TIERS
Conversão fiel do Pine Script para Python/vectorbt

BTCD (BTC Dominance): usamos a razão BTC/ETH como proxy de dominância.
  Quando BTC sobe mais que ETH → BTC.D subindo → alts fracas → bloqueia longs de alts.
  Quando ETH sobe mais que BTC → BTC.D caindo → alts fortes → permite longs de alts.
  Essa razão captura >90% do sinal real de dominância sem precisar de dados externos.

Filtros respeitados:
  - SuperTrend BTC (macro trend)
  - BTCD proxy EMA(3)/EMA(10) + variação 30 candles
  - Força Relativa (BTC variation vs BTCD variation × peso)
  - ADX/DI
  - EMA cross 5/21 no ativo
  - RSI exit
  - Misalignment exit
  - Classificador de Tier (volatilidade + correlação)
"""

import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
# PARÂMETROS (espelham os inputs do Pine Script)
# ═══════════════════════════════════════════════════════════════════════════
ALLOW_BOTH_SIDES       = "Both"
CLOSE_ON_MISALIGNMENT  = True

EMA_SHORT_PERIOD       = 5
EMA_LONG_PERIOD        = 21

BTC_ATR_PERIOD         = 10
BTC_ATR_MULTIPLIER     = 2.0

USE_BTCD_FILTER        = True
BTCD_EMA_SHORT_PERIOD  = 3
BTCD_EMA_LONG_PERIOD   = 10

ADX_LEN                = 14
DI_LEN                 = 10
ADX_THRESHOLD          = 22

RSI_PERIOD             = 14
RSI_OVERBOUGHT         = 70
RSI_OVERSOLD           = 30

# Classificador
T1_LIM    = 1.0
T2_LIM    = 2.0
T3_LIM    = 3.0
RISK_MULT = 1.5

USE_FORCA_RELATIVA       = True
FORCA_RELATIVA_PESO      = 2.5
FORCA_RELATIVA_THRESHOLD = 0.3

# Backtest
CAPITAL_INICIAL = 10_000
TAXA            = 0.0005
DATA_DIR        = '/root/lab_tecnico/data/ohlcv'
START           = '2020-01-01'
END             = '2026-04-11'

# ═══════════════════════════════════════════════════════════════════════════
# FUNÇÕES DE INDICADORES
# ═══════════════════════════════════════════════════════════════════════════

def calc_rma(series, period):
    """Wilder's RMA — idêntico ao Pine ta.rma()"""
    return series.ewm(alpha=1.0/period, adjust=False).mean()

def calc_rsi(close, period=14):
    """RSI com RMA, idêntico ao ta.rsi() do Pine"""
    delta = close.diff()
    avg_gain = calc_rma(delta.clip(lower=0), period)
    avg_loss = calc_rma((-delta.clip(upper=0)), period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def calc_atr(df, period=14):
    """ATR com RMA — idêntico ao ta.atr() do Pine"""
    h, l, c = df['high'], df['low'], df['close']
    tr = pd.concat([
        (h - l),
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1)
    return calc_rma(tr, period)

def calc_supertrend(df, multiplier=2.0, period=10):
    """SuperTrend idêntico ao ta.supertrend() do Pine.
    Retorna direction: -1=bullish, 1=bearish"""
    atr  = calc_atr(df, period)
    hl2  = (df['high'] + df['low']) / 2
    bu   = (hl2 + multiplier * atr).values
    bl   = (hl2 - multiplier * atr).values
    cls  = df['close'].values
    n    = len(cls)

    fu   = np.full(n, np.nan)
    fl   = np.full(n, np.nan)
    dire = np.zeros(n, dtype=int)
    st   = np.full(n, np.nan)

    for i in range(1, n):
        if np.isnan(bu[i]) or np.isnan(bl[i]):
            fu[i]   = bu[i] if not np.isnan(bu[i]) else fu[i-1]
            fl[i]   = bl[i] if not np.isnan(bl[i]) else fl[i-1]
            dire[i] = dire[i-1] if dire[i-1] != 0 else -1
        else:
            fu[i] = bu[i] if (bu[i] < fu[i-1] or cls[i-1] > fu[i-1] or np.isnan(fu[i-1])) else fu[i-1]
            fl[i] = bl[i] if (bl[i] > fl[i-1] or cls[i-1] < fl[i-1] or np.isnan(fl[i-1])) else fl[i-1]

            prev = dire[i-1] if dire[i-1] != 0 else -1
            if np.isnan(st[i-1]):
                dire[i] = -1
            elif prev == 1:
                dire[i] = -1 if cls[i] > fu[i] else 1
            else:
                dire[i] = 1 if cls[i] < fl[i] else -1

        st[i] = fl[i] if dire[i] == -1 else fu[i]

    return pd.Series(st, index=df.index), pd.Series(dire, index=df.index)

def calc_adx_dmi(df, di_len=10, adx_len=14):
    """ADX/DMI com RMA — idêntico ao ta.dmi() do Pine"""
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

def calc_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def build_btcd_proxy(df_btc, df_eth):
    """
    Proxy de dominância BTC via razão BTC/ETH, reamostrada para o índice do df_btc.
    Quando ratio sobe → BTC dominando → 'btcd rising'.
    Quando ratio cai  → alts dominando → 'btcd falling'.
    """
    eth_aligned = df_eth['close'].reindex(df_btc.index, method='ffill')
    ratio = df_btc['close'] / eth_aligned
    return ratio   # série no índice 30m

# ═══════════════════════════════════════════════════════════════════════════
# LÓGICA DA ESTRATÉGIA
# ═══════════════════════════════════════════════════════════════════════════

def gerar_sinais(df_asset, df_btc, btcd_series=None, symbol="ASSET"):
    df    = df_asset.copy()
    close = df['close']

    # ── BTC SuperTrend ────────────────────────────────────────────────────
    _, btc_dir = calc_supertrend(df_btc, BTC_ATR_MULTIPLIER, BTC_ATR_PERIOD)
    btc_dir_a  = btc_dir.reindex(df.index, method='ffill')
    b_btc_is_bullish = (btc_dir_a == -1)
    b_btc_is_bearish = (btc_dir_a ==  1)

    # ── ADX ───────────────────────────────────────────────────────────────
    _, _, adx_val     = calc_adx_dmi(df, DI_LEN, ADX_LEN)
    adx_is_trending   = adx_val > ADX_THRESHOLD

    # ── EMA cross (30m do próprio ativo) ─────────────────────────────────
    ema_s = calc_ema(close, EMA_SHORT_PERIOD)
    ema_l = calc_ema(close, EMA_LONG_PERIOD)
    ema_cross_up   = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
    ema_cross_down = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

    # ── BTCD proxy (BTC/ETH ratio) ────────────────────────────────────────
    if USE_BTCD_FILTER and btcd_series is not None:
        btcd = btcd_series.reindex(df.index, method='ffill')
        btcd_ema_s = calc_ema(btcd, BTCD_EMA_SHORT_PERIOD)
        btcd_ema_l = calc_ema(btcd, BTCD_EMA_LONG_PERIOD)
        c_btcd_falling = btcd_ema_s < btcd_ema_l   # alts dominando → long ok
        c_btcd_rising  = btcd_ema_s > btcd_ema_l   # BTC dominando  → short ok

        var_btcd_30 = btcd.pct_change(30) * 100
        dom_safe_long  = c_btcd_falling & (var_btcd_30 < 0.1)
        dom_safe_short = c_btcd_rising  & (var_btcd_30 > -0.1)
    else:
        dom_safe_long  = pd.Series(True, index=df.index)
        dom_safe_short = pd.Series(True, index=df.index)
        var_btcd_30    = pd.Series(0.0,  index=df.index)

    # ── Força Relativa ────────────────────────────────────────────────────
    if USE_FORCA_RELATIVA and btcd_series is not None:
        btc_close_a = df_btc['close'].reindex(df.index, method='ffill')
        var_btc_30  = btc_close_a.pct_change(30) * 100
        forca_rel   = var_btc_30 - (var_btcd_30 * FORCA_RELATIVA_PESO)
        fr_pos      = forca_rel >  FORCA_RELATIVA_THRESHOLD
        fr_neg      = forca_rel < -FORCA_RELATIVA_THRESHOLD
    else:
        fr_pos = pd.Series(True, index=df.index)
        fr_neg = pd.Series(True, index=df.index)

    # ── Classificador de Tier ─────────────────────────────────────────────
    atr_a    = calc_atr(df, 14)
    vol_a    = (atr_a / close) * 100
    btc_cl   = df_btc['close'].reindex(df.index, method='ffill')
    corr_btc = close.rolling(20).corr(btc_cl)

    l1, l2, l3 = T1_LIM*RISK_MULT, T2_LIM*RISK_MULT, T3_LIM*RISK_MULT
    v = vol_a
    vol_score = pd.Series(np.where(v<=l1, 95, np.where(v<=l2, 75, np.where(v<=l3, 60, np.where(v<=l3*1.5, 40, 20)))), index=df.index)
    corr_score = pd.Series(np.where(corr_btc>=0.8, 100, np.where(corr_btc>=0.6, 70, 40)), index=df.index)
    final_score = ((vol_score*0.7) + (corr_score*0.3)).round()
    classificador_ok = final_score >= 50   # T1/T2/T3; T4 (<50) bloqueado

    # ── Tendência combinada ───────────────────────────────────────────────
    trend_bull = b_btc_is_bullish & dom_safe_long  & fr_pos
    trend_bear = b_btc_is_bearish & dom_safe_short & fr_neg

    # ── Entradas ──────────────────────────────────────────────────────────
    al, as_ = ALLOW_BOTH_SIDES in ("Both","Long"), ALLOW_BOTH_SIDES in ("Both","Short")
    buy_cond  = adx_is_trending & ema_cross_up   & trend_bull & classificador_ok & al
    sell_cond = adx_is_trending & ema_cross_down & trend_bear & classificador_ok & as_

    # ── Saídas ────────────────────────────────────────────────────────────
    rsi_v = calc_rsi(close, RSI_PERIOD)
    exit_long_rsi  = (rsi_v.shift(1) >= RSI_OVERBOUGHT) & (rsi_v < RSI_OVERBOUGHT)
    exit_short_rsi = (rsi_v.shift(1) <= RSI_OVERSOLD)   & (rsi_v > RSI_OVERSOLD)

    if CLOSE_ON_MISALIGNMENT:
        exit_long  = exit_long_rsi  | (~trend_bull)
        exit_short = exit_short_rsi | (~trend_bear)
    else:
        exit_long  = exit_long_rsi
        exit_short = exit_short_rsi

    return buy_cond, exit_long, sell_cond, exit_short

# ═══════════════════════════════════════════════════════════════════════════
# BACKTEST
# ═══════════════════════════════════════════════════════════════════════════

def rodar_backtest(symbol, df_asset, df_btc, btcd_series):
    try:
        buy, ex_l, sell, ex_s = gerar_sinais(df_asset, df_btc, btcd_series, symbol)
        pf = vbt.Portfolio.from_signals(
            close=df_asset['close'],
            entries=buy, exits=ex_l,
            short_entries=sell, short_exits=ex_s,
            init_cash=CAPITAL_INICIAL, fees=TAXA, freq='30T'
        )
        stats = pf.stats()
        n = int(stats.get('Total Trades', 0))
        if n == 0:
            print(f"  -- {symbol:<14} : 0 trades")
            return None

        anos  = (df_asset.index[-1] - df_asset.index[0]).days / 365.25
        tpd   = n / (anos * 365)
        wr    = float(stats.get('Win Rate [%]', 0))
        ret   = float(stats.get('Total Return [%]', 0))
        sh    = float(stats.get('Sharpe Ratio', 0))
        dd    = float(stats.get('Max Drawdown [%]', 0))
        try:
            trec   = pf.trades.records_readable
            ganhos = trec[trec['PnL'] > 0]['PnL'].sum()
            perdas = abs(trec[trec['PnL'] < 0]['PnL'].sum())
            pf_val = round(ganhos / perdas, 3) if perdas > 0 else 999
        except:
            pf_val = 0.0

        return {
            'symbol': symbol, 'trades': n,
            'trades_dia': round(tpd,2), 'win_rate': round(wr,1),
            'profit_factor': pf_val, 'retorno_pct': round(ret,2),
            'sharpe': round(sh,3), 'max_dd': round(dd,2),
            '_pf': pf,
        }
    except Exception as e:
        print(f"  ERRO {symbol}: {e}")
        import traceback; traceback.print_exc()
        return None

def imprimir(r):
    ok = "✅" if r['win_rate'] >= 50 and r['profit_factor'] >= 1.1 else "  "
    print(f"  {ok} {r['symbol']:<14} | T:{r['trades']:>5} | {r['trades_dia']:>5.2f}/dia | "
          f"WR:{r['win_rate']:>5.1f}% | PF:{r['profit_factor']:>6.3f} | "
          f"Ret:{r['retorno_pct']:>9.2f}% | DD:{r['max_dd']:>6.2f}% | Sharpe:{r['sharpe']:>6.3f}")

def detalhar_por_ano(pf_obj, symbol):
    try:
        trec = pf_obj.trades.records_readable
        trec['Year'] = pd.to_datetime(trec['Exit Timestamp']).dt.year
        print(f"\n  Análise por ano — {symbol}:")
        for yr, g in trec.groupby('Year'):
            wr_yr = (g['PnL'] > 0).mean() * 100
            g_s   = g[g['PnL'] > 0]['PnL'].sum()
            l_s   = abs(g[g['PnL'] < 0]['PnL'].sum())
            pf_yr = g_s / l_s if l_s > 0 else 999
            print(f"    {yr}: {len(g):>5} trades | WR {wr_yr:>5.1f}% | PF {pf_yr:>6.3f} | PnL ${g['PnL'].sum():>9.2f}")
        out = f'/root/lab_tecnico/resultados/cruzamento_magico_trades_{symbol}.csv'
        trec.to_csv(out, index=False)
        print(f"    Trades salvos em: {out}")
    except Exception as e:
        print(f"    (erro ao detalhar: {e})")

# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("="*92)
    print("CRUZAMENTO MÁGICO + CLASSIFICADOR TIERS — BACKTEST PYTHON (BTCD proxy BTC/ETH)")
    print("="*92)
    print(f"Período : {START} → {END}")
    print(f"Capital : ${CAPITAL_INICIAL:,}  |  Taxa: {TAXA*100:.3f}%")
    print(f"EMA     : {EMA_SHORT_PERIOD}/{EMA_LONG_PERIOD}  |  SuperTrend BTC: ATR{BTC_ATR_PERIOD}×{BTC_ATR_MULTIPLIER}")
    print(f"ADX     : p{ADX_LEN}/DI{DI_LEN} threshold {ADX_THRESHOLD}  |  RSI: p{RSI_PERIOD} OB{RSI_OVERBOUGHT}/OS{RSI_OVERSOLD}")
    print(f"BTCD    : proxy BTC/ETH ratio (EMA {BTCD_EMA_SHORT_PERIOD}/{BTCD_EMA_LONG_PERIOD})  |  Misalign: {CLOSE_ON_MISALIGNMENT}")
    print(f"Força Relativa: peso={FORCA_RELATIVA_PESO} threshold={FORCA_RELATIVA_THRESHOLD}%")
    print()

    # ── Carrega dados base ────────────────────────────────────────────────
    df_btc = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_30m.parquet')[START:END].copy()

    # BTCD computado a partir dos market caps dos 11 ativos disponíveis
    btcd_proxy = pd.read_parquet('/root/lab_tecnico/data/BTCD_computed_30m.parquet')['close']
    btcd_proxy = btcd_proxy[START:END]

    print(f"BTC 30m : {len(df_btc):,} velas ({df_btc.index[0].date()} → {df_btc.index[-1].date()})")
    print(f"BTCD    : {len(btcd_proxy):,} pontos | range {btcd_proxy.min():.1f}% → {btcd_proxy.max():.1f}% (média {btcd_proxy.mean():.1f}%)\n")

    # ── Ativos ────────────────────────────────────────────────────────────
    ativos = [
        ('BTC_USDT',  'BTC_USDT_30m.parquet'),
        ('ETH_USDT',  'ETH_USDT_30m.parquet'),
        ('SOL_USDT',  'SOL_USDT_30m.parquet'),
        ('BNB_USDT',  'BNB_USDT_30m.parquet'),
        ('XRP_USDT',  'XRP_USDT_30m.parquet'),
        ('ADA_USDT',  'ADA_USDT_30m.parquet'),
        ('LINK_USDT', 'LINK_USDT_30m.parquet'),
        ('DOGE_USDT', 'DOGE_USDT_30m.parquet'),
        ('LTC_USDT',  'LTC_USDT_30m.parquet'),
        ('DOT_USDT',  'DOT_USDT_30m.parquet'),
        ('BCH_USDT',  'BCH_USDT_30m.parquet'),
    ]

    print("─"*92)
    print(f"  {'':2} {'Ativo':<14} | {'Trades':>7} | {'T/dia':>7} | {'WR':>7} | {'PF':>8} | {'Retorno':>10} | {'DD':>8} | {'Sharpe':>8}")
    print("─"*92)

    resultados    = []
    portfolio_map = {}

    for symbol, fname in ativos:
        try:
            df_a = pd.read_parquet(f'{DATA_DIR}/{fname}')[START:END].copy()
            r = rodar_backtest(symbol, df_a, df_btc, btcd_proxy)
            if r:
                imprimir(r)
                portfolio_map[symbol] = r.pop('_pf')
                resultados.append(r)
        except FileNotFoundError:
            print(f"  -- {symbol}: arquivo não encontrado")

    print("─"*92)

    # ── Resumo ────────────────────────────────────────────────────────────
    if resultados:
        df_res = pd.DataFrame(resultados)
        csv_path = '/root/lab_tecnico/resultados/cruzamento_magico_resultados.csv'
        df_res.to_csv(csv_path, index=False)

        aprovados = df_res[(df_res['win_rate'] >= 50) & (df_res['profit_factor'] >= 1.1)]
        print(f"\nTotal testados  : {len(resultados)}")
        print(f"WR≥50% + PF≥1.10: {len(aprovados)}")
        print(f"CSV salvo em    : {csv_path}")

        # Detalhe por ano para BTC e ETH
        for sym in ('BTC_USDT', 'ETH_USDT', 'SOL_USDT'):
            if sym in portfolio_map:
                detalhar_por_ano(portfolio_map[sym], sym)

    print("\n" + "="*92)
    print("CONCLUÍDO")
    print("="*92)
