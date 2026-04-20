"""
OTIMIZADOR DO CRUZAMENTO MÁGICO
Busca exaustiva em 3 fases:
  Fase 1 — Estrutura de saída + EMA + ADX (parâmetros de entrada/saída)
  Fase 2 — SuperTrend BTC (parâmetros do filtro macro)
  Fase 3 — Combinação dos melhores de cada fase + variantes estruturais

Ativos-alvo: ETH, XRP, ADA, LINK, LTC (os 5 que foram lucrativos com BTCD real)
"""

import pandas as pd
import numpy as np
import vectorbt as vbt
import warnings, itertools
warnings.filterwarnings('ignore')

DATA_DIR = '/root/lab_tecnico/data/ohlcv'
OUT_DIR  = '/root/lab_tecnico/resultados'
START, END = '2020-01-01', '2026-04-11'
CAPITAL = 10_000
TAXA    = 0.0005

# ── Indicadores base ─────────────────────────────────────────────────────────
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
    dire, st = np.zeros(n, dtype=int), np.full(n, np.nan)
    for i in range(1, n):
        fu[i] = bu[i] if (np.isnan(fu[i-1]) or bu[i] < fu[i-1] or cls[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = bl[i] if (np.isnan(fl[i-1]) or bl[i] > fl[i-1] or cls[i-1] < fl[i-1]) else fl[i-1]
        prev = dire[i-1] if dire[i-1] != 0 else -1
        if np.isnan(st[i-1]): dire[i] = -1
        elif prev == 1: dire[i] = -1 if cls[i] > fu[i] else 1
        else: dire[i] = 1 if cls[i] < fl[i] else -1
        st[i] = fl[i] if dire[i] == -1 else fu[i]
    return pd.Series(dire, index=df.index)

def calc_adx(df, di_len=10, adx_len=14):
    h, l = df['high'], df['low']
    up, dn = h.diff(), l.shift(1) - l
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    atr = calc_atr(df, di_len)
    pdi = 100 * calc_rma(pdm, di_len) / atr.replace(0, np.nan)
    mdi = 100 * calc_rma(mdm, di_len) / atr.replace(0, np.nan)
    dx  = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return calc_rma(dx, adx_len)

def calc_ema(s, p):
    return s.ewm(span=p, adjust=False).mean()

# ── Carrega dados ─────────────────────────────────────────────────────────────
print("Carregando dados...")
df_btc  = pd.read_parquet(f'{DATA_DIR}/BTC_USDT_30m.parquet')[START:END].copy()
df_eth  = pd.read_parquet(f'{DATA_DIR}/ETH_USDT_30m.parquet')[START:END].copy()
btcd    = pd.read_parquet('/root/lab_tecnico/data/BTCD_real_30m.parquet')['close'][START:END]
ANOS    = (df_btc.index[-1] - df_btc.index[0]).days / 365.25
df_xrp  = pd.read_parquet(f'{DATA_DIR}/XRP_USDT_30m.parquet')[START:END].copy()
df_ada  = pd.read_parquet(f'{DATA_DIR}/ADA_USDT_30m.parquet')[START:END].copy()
df_link = pd.read_parquet(f'{DATA_DIR}/LINK_USDT_30m.parquet')[START:END].copy()
df_ltc  = pd.read_parquet(f'{DATA_DIR}/LTC_USDT_30m.parquet')[START:END].copy()
ATIVOS  = [('ETH', df_eth), ('XRP', df_xrp), ('ADA', df_ada), ('LINK', df_link), ('LTC', df_ltc)]
print(f"  ETH: {len(df_eth):,}v | XRP: {len(df_xrp):,}v | ADA: {len(df_ada):,}v | LINK: {len(df_link):,}v | LTC: {len(df_ltc):,}v")

# ── Pré-computa SuperTrends BTC ───────────────────────────────────────────────
print("Pré-computando SuperTrends BTC...")
ST_CONFIGS = list(itertools.product([5,7,10,14,20], [1.5, 2.0, 2.5, 3.0, 3.5]))
ST_CACHE   = {}
for atr_p, mult in ST_CONFIGS:
    ST_CACHE[(atr_p, mult)] = calc_supertrend(df_btc, mult, atr_p)
    print(f"  ST {atr_p}×{mult:.1f} ✓", end=' ', flush=True)
print()

# ── Pré-computa BTCD EMA combos ───────────────────────────────────────────────
BTCD_CONFIGS = list(itertools.product([3,5,7], [8,10,15,20]))
BTCD_CACHE   = {}
for es, el in BTCD_CONFIGS:
    ema_s = calc_ema(btcd, es)
    ema_l = calc_ema(btcd, el)
    falling = ema_s < ema_l
    rising  = ema_s > ema_l
    var30   = btcd.pct_change(30) * 100
    BTCD_CACHE[(es,el)] = (falling, rising, var30)

# ── Pré-computa ADX por ativo ─────────────────────────────────────────────────
ADX_CACHE = {sym: calc_adx(df) for sym, df in ATIVOS}

# ── Backtest core ─────────────────────────────────────────────────────────────
def bt(df, entries, exits, short_entries, short_exits):
    try:
        pf = vbt.Portfolio.from_signals(
            close=df['close'],
            entries=entries, exits=exits,
            short_entries=short_entries, short_exits=short_exits,
            init_cash=CAPITAL, fees=TAXA, freq='30T'
        )
        stats = pf.stats()
        n = int(stats.get('Total Trades', 0))
        if n < 30: return None
        wr  = float(stats.get('Win Rate [%]', 0))
        ret = float(stats.get('Total Return [%]', 0))
        sh  = float(stats.get('Sharpe Ratio', 0))
        dd  = float(stats.get('Max Drawdown [%]', 0))
        tr  = pf.trades.records_readable
        g   = tr[tr['PnL'] > 0]['PnL'].sum()
        l   = abs(tr[tr['PnL'] < 0]['PnL'].sum())
        pf_v = round(g / l, 3) if l > 0 else 999
        return {'n': n, 'tpd': round(n/(ANOS*365),2), 'wr': round(wr,1),
                'pf': pf_v, 'ret': round(ret,2), 'sh': round(sh,3), 'dd': round(dd,2)}
    except:
        return None

def score(r):
    """Pontuação composta: recompensa PF, WR e Sharpe, penaliza DD"""
    if r is None: return -999
    return (r['pf'] * (r['wr']/50) * max(r['sh'], 0.01)) - (r['dd']/100)

RESULTADOS = []

def registrar(cfg, stats_per_ativo):
    valid = {k:v for k,v in stats_per_ativo.items() if v}
    if not valid: return
    avg_pf  = np.mean([v['pf']  for v in valid.values()])
    avg_wr  = np.mean([v['wr']  for v in valid.values()])
    avg_sh  = np.mean([v['sh']  for v in valid.values()])
    avg_dd  = np.mean([v['dd']  for v in valid.values()])
    avg_ret = np.mean([v['ret'] for v in valid.values()])
    avg_n   = np.mean([v['n']   for v in valid.values()])
    sc      = score({'pf':avg_pf,'wr':avg_wr,'sh':avg_sh,'dd':avg_dd,'ret':avg_ret,'n':avg_n})
    RESULTADOS.append({**cfg,
        'avg_pf': round(avg_pf,3), 'avg_wr': round(avg_wr,1),
        'avg_sh': round(avg_sh,3), 'avg_dd': round(avg_dd,2),
        'avg_ret': round(avg_ret,2), 'avg_n': int(avg_n), 'score': round(sc,4)
    })

# ═══════════════════════════════════════════════════════════════════════════════
# FASE 1 — Estrutura de saída + EMA + ADX
# (ST fixo 10×2.0, BTCD EMA 3/10, FR off)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("FASE 1 — Saída + EMA pairs + ADX threshold")
print("="*70)

EMA_PAIRS    = [(3,13),(3,21),(5,13),(5,21),(8,21),(8,34),(5,34),(3,8),(13,34),(3,34),(5,55),(8,55),(13,55)]
ADX_THRESHS  = [15, 18, 20, 22, 25, 28, 30, 35]
RSI_PAIRS    = [(60,40),(65,35),(70,30),(75,25),(80,20),(85,15)]
MISALIGN_OPT = [True, False]

# Fix para fase 1
ST_DIR_F1  = ST_CACHE[(10, 2.0)]
btcd_fall1, btcd_rise1, var30_1 = BTCD_CACHE[(3,10)]
DOM_LONG_F1  = btcd_fall1 & (var30_1 < 0.1)
DOM_SHORT_F1 = btcd_rise1 & (var30_1 > -0.1)

total_f1 = len(EMA_PAIRS)*len(ADX_THRESHS)*len(RSI_PAIRS)*len(MISALIGN_OPT)
print(f"Combinações: {total_f1:,}")

cnt = 0
for (es,el), adx_th, (rob,ros), misalign in itertools.product(EMA_PAIRS, ADX_THRESHS, RSI_PAIRS, MISALIGN_OPT):
    cnt += 1
    if cnt % 100 == 0: print(f"  {cnt}/{total_f1}...", flush=True)

    per_ativo = {}
    for sym, df in ATIVOS:
        adx_v = ADX_CACHE[sym]
        adx_ok = adx_v > adx_th
        ema_s  = calc_ema(df['close'], es)
        ema_l  = calc_ema(df['close'], el)
        cx_up  = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
        cx_dn  = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

        btc_dir_a  = ST_DIR_F1.reindex(df.index, method='ffill')
        bull = (btc_dir_a == -1) & DOM_LONG_F1.reindex(df.index, method='ffill')
        bear = (btc_dir_a ==  1) & DOM_SHORT_F1.reindex(df.index, method='ffill')

        rsi_v = calc_rsi(df['close'], 14)
        ex_l_rsi = (rsi_v.shift(1) >= rob) & (rsi_v < rob)
        ex_s_rsi = (rsi_v.shift(1) <= ros) & (rsi_v > ros)

        if misalign:
            ex_l = ex_l_rsi | (~bull)
            ex_s = ex_s_rsi | (~bear)
        else:
            ex_l = ex_l_rsi
            ex_s = ex_s_rsi

        entries = adx_ok & cx_up & bull
        shorts  = adx_ok & cx_dn & bear
        per_ativo[sym] = bt(df, entries, ex_l, shorts, ex_s)

    registrar({'fase':'F1','ema':f'{es}/{el}','adx':adx_th,'rsi':f'{rob}/{ros}',
               'misalign':misalign,'st':'10x2.0','btcd':'3/10','fr':False}, per_ativo)

# ═══════════════════════════════════════════════════════════════════════════════
# FASE 2 — SuperTrend BTC (usa melhores EMA/ADX da Fase 1)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("FASE 2 — SuperTrend BTC (ATR period × multiplier)")
print("="*70)

# Pega top 5 configs da Fase 1
top_f1 = sorted(RESULTADOS, key=lambda x: x['score'], reverse=True)[:8]
print("Top 5 configs Fase 1:")
for r in top_f1:
    print(f"  EMA {r['ema']} | ADX {r['adx']} | RSI {r['rsi']} | misalign={r['misalign']} → score={r['score']:.4f} WR={r['avg_wr']}% PF={r['avg_pf']}")

cnt2 = 0
for cfg in top_f1:
    es, el    = map(int, cfg['ema'].split('/'))
    adx_th    = cfg['adx']
    rob, ros  = map(int, cfg['rsi'].split('/'))
    misalign  = cfg['misalign']
    btcd_fall, btcd_rise, var30 = BTCD_CACHE[(3,10)]

    for (atr_p, mult) in ST_CONFIGS:
        cnt2 += 1
        st_dir = ST_CACHE[(atr_p, mult)]
        per_ativo = {}
        for sym, df in ATIVOS:
            adx_v = ADX_CACHE[sym]
            adx_ok = adx_v > adx_th
            ema_s  = calc_ema(df['close'], es)
            ema_l  = calc_ema(df['close'], el)
            cx_up  = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
            cx_dn  = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

            st_a = st_dir.reindex(df.index, method='ffill')
            dom_long  = btcd_fall.reindex(df.index, method='ffill') & (var30.reindex(df.index,method='ffill') < 0.1)
            dom_short = btcd_rise.reindex(df.index, method='ffill') & (var30.reindex(df.index,method='ffill') > -0.1)
            bull = (st_a == -1) & dom_long
            bear = (st_a ==  1) & dom_short

            rsi_v = calc_rsi(df['close'], 14)
            ex_l_r = (rsi_v.shift(1) >= rob) & (rsi_v < rob)
            ex_s_r = (rsi_v.shift(1) <= ros) & (rsi_v > ros)
            ex_l   = ex_l_r | (~bull) if misalign else ex_l_r
            ex_s   = ex_s_r | (~bear) if misalign else ex_s_r

            per_ativo[sym] = bt(df, adx_ok & cx_up & bull, ex_l, adx_ok & cx_dn & bear, ex_s)

        registrar({'fase':'F2','ema':cfg['ema'],'adx':adx_th,'rsi':cfg['rsi'],
                   'misalign':misalign,'st':f'{atr_p}x{mult}','btcd':'3/10','fr':False}, per_ativo)

print(f"  Fase 2: {cnt2} combinações testadas")

# ═══════════════════════════════════════════════════════════════════════════════
# FASE 3 — BTCD EMA + Força Relativa (usa melhores da Fase 2)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("FASE 3 — BTCD EMA pairs + Força Relativa")
print("="*70)

top_f2 = sorted([r for r in RESULTADOS if r['fase']=='F2'], key=lambda x: x['score'], reverse=True)[:8]
print("Top 5 configs Fase 2:")
for r in top_f2:
    print(f"  EMA {r['ema']} | ADX {r['adx']} | ST {r['st']} | misalign={r['misalign']} → score={r['score']:.4f} WR={r['avg_wr']}% PF={r['avg_pf']}")

FR_CONFIGS = [
    (False, 2.5, 0.3),
    (True,  1.5, 0.1),
    (True,  2.0, 0.1),
    (True,  2.0, 0.2),
    (True,  2.5, 0.2),
    (True,  2.5, 0.3),
    (True,  3.0, 0.2),
    (True,  3.0, 0.3),
    (True,  3.5, 0.3),
]

cnt3 = 0
for cfg in top_f2:
    es, el   = map(int, cfg['ema'].split('/'))
    adx_th   = cfg['adx']
    rob, ros = map(int, cfg['rsi'].split('/'))
    misalign = cfg['misalign']
    atr_p, mult = map(float, cfg['st'].split('x'))
    atr_p = int(atr_p)
    st_dir = ST_CACHE[(atr_p, mult)]

    for (btcd_es, btcd_el) in BTCD_CONFIGS:
        btcd_fall, btcd_rise, var30 = BTCD_CACHE[(btcd_es, btcd_el)]
        for (use_fr, fr_peso, fr_thresh) in FR_CONFIGS:
            cnt3 += 1
            per_ativo = {}
            for sym, df in ATIVOS:
                adx_v = ADX_CACHE[sym]
                adx_ok = adx_v > adx_th
                ema_s = calc_ema(df['close'], es)
                ema_l = calc_ema(df['close'], el)
                cx_up = (ema_s.shift(1) <= ema_l.shift(1)) & (ema_s > ema_l)
                cx_dn = (ema_s.shift(1) >= ema_l.shift(1)) & (ema_s < ema_l)

                st_a = st_dir.reindex(df.index, method='ffill')
                bf   = btcd_fall.reindex(df.index, method='ffill')
                br   = btcd_rise.reindex(df.index, method='ffill')
                v30  = var30.reindex(df.index, method='ffill')
                dom_l = bf & (v30 < 0.1)
                dom_s = br & (v30 > -0.1)

                if use_fr:
                    btc_cl = df_btc['close'].reindex(df.index, method='ffill')
                    var_btc = btc_cl.pct_change(30) * 100
                    fr_val  = var_btc - (v30 * fr_peso)
                    fr_pos  = fr_val >  fr_thresh
                    fr_neg  = fr_val < -fr_thresh
                else:
                    fr_pos = pd.Series(True, index=df.index)
                    fr_neg = pd.Series(True, index=df.index)

                bull = (st_a == -1) & dom_l & fr_pos
                bear = (st_a ==  1) & dom_s & fr_neg

                rsi_v = calc_rsi(df['close'], 14)
                ex_l_r = (rsi_v.shift(1) >= rob) & (rsi_v < rob)
                ex_s_r = (rsi_v.shift(1) <= ros) & (rsi_v > ros)
                ex_l   = ex_l_r | (~bull) if misalign else ex_l_r
                ex_s   = ex_s_r | (~bear) if misalign else ex_s_r

                per_ativo[sym] = bt(df, adx_ok & cx_up & bull, ex_l, adx_ok & cx_dn & bear, ex_s)

            registrar({'fase':'F3','ema':cfg['ema'],'adx':adx_th,'rsi':cfg['rsi'],
                       'misalign':misalign,'st':cfg['st'],
                       'btcd':f'{btcd_es}/{btcd_el}',
                       'fr':use_fr,'fr_peso':fr_peso,'fr_thresh':fr_thresh}, per_ativo)

print(f"  Fase 3: {cnt3} combinações testadas")

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTADO FINAL
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("RESULTADO FINAL — TOP 20 CONFIGS (score composto)")
print("="*70)

df_res = pd.DataFrame(RESULTADOS)
df_res.to_csv(f'{OUT_DIR}/otimizacao_cruzamento_BTCD_real.csv', index=False)

top20 = df_res.nlargest(20, 'score')
print(f"\n{'#':<3} {'EMA':<8} {'ADX':<5} {'RSI':<8} {'ST':<8} {'BTCD':<6} {'FR':<5} {'Mis':<5} | {'WR':>6} {'PF':>7} {'Ret':>8} {'DD':>7} {'Sh':>7} | {'Score':>8}")
print("─"*105)
for i, (_, r) in enumerate(top20.iterrows(), 1):
    fr_str = f"✓{r.get('fr_peso','')}" if r['fr'] else "✗"
    print(f"{i:<3} {r['ema']:<8} {r['adx']:<5} {r['rsi']:<8} {r['st']:<8} {r['btcd']:<6} {fr_str:<5} {str(r['misalign'])[:1]:<5} | "
          f"{r['avg_wr']:>6.1f}% {r['avg_pf']:>7.3f} {r['avg_ret']:>8.1f}% {r['avg_dd']:>7.2f}% {r['avg_sh']:>7.3f} | {r['score']:>8.4f}")

best = top20.iloc[0]
print(f"\n{'='*70}")
print(f"MELHOR CONFIG:")
print(f"  EMA         : {best['ema']}")
print(f"  ADX thresh  : {best['adx']}")
print(f"  RSI OB/OS   : {best['rsi']}")
print(f"  SuperTrend  : {best['st']}")
print(f"  BTCD EMA    : {best['btcd']}")
print(f"  Força Rel   : {best['fr']}")
print(f"  Misalignment: {best['misalign']}")
print(f"  WR médio    : {best['avg_wr']}%  |  PF médio: {best['avg_pf']}  |  Sharpe: {best['avg_sh']}")
print(f"  Retorno     : {best['avg_ret']}%  |  DD: {best['avg_dd']}%")
print(f"  Score       : {best['score']}")
print(f"\nCSV completo : {OUT_DIR}/otimizacao_cruzamento_BTCD_real.csv")
print(f"Total testado: {len(RESULTADOS)} combinações")
