# Cruzamento Mágico — Python Backtest Engine

Conversão quantitativa completa da estratégia **Cruzamento Mágico + Classificador Tiers** de Pine Script para Python, com otimização exaustiva de parâmetros e validação rigorosa.

## Resultados em destaque

| Métrica | Valor |
|---------|-------|
| Período testado | Jan 2020 → Abr 2026 (6.3 anos) |
| Ativos aprovados | **8/9** (WR ≥ 50%, PF ≥ 1.10) |
| WR médio | **69.2%** |
| PF médio | **1.340** |
| Sharpe médio | **1.258** |
| OOS vs IS (WR) | **+1.9pp** (melhora fora da amostra) |
| Combinações testadas | **2.312** |

## Estrutura

```
cruzamento_magico.py        → Backtest principal
otimizador_cruzamento.py    → Otimizador 3 fases
analise_anual.py            → Consistência ano a ano
walkforward.py              → Validação out-of-sample
dados/BTCD_real_30m.parquet → BTC Dominance real (TradingView)
resultados/                 → CSVs com todos os resultados
docs/RELATORIO_COMPLETO.md  → Relatório técnico detalhado
```

## Configuração Otimizada

```python
EMA_SHORT=3, EMA_LONG=13
ADX_THRESHOLD=15
RSI_OB=65, RSI_OS=35
BTC_SUPERTREND: ATR5 × 2.5
BTCD_EMA: 3/10
Força Relativa: peso=1.5, threshold=0.1%
CLOSE_ON_MISALIGNMENT=False
```

## Leia o relatório completo

→ [`docs/RELATORIO_COMPLETO.md`](docs/RELATORIO_COMPLETO.md)
