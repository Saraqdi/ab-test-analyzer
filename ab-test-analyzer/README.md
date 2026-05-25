# A/B Test Analyzer — análise estatística de experimentos

> Ferramenta para planejar e avaliar testes A/B com rigor estatístico: cálculo de tamanho de amostra, análise frequentista (z-test, t-test), análise bayesiana e visualização do resultado para tomada de decisão.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14-orange.svg)](https://www.statsmodels.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## TL;DR

Testes A/B mal analisados levam empresas a lançar features ruins ou matar features boas. Este projeto resolve três problemas comuns:

1. **Tamanho de amostra inadequado:** rodar até "ver diferença" infla taxa de falso positivo. O módulo `sample_size` calcula o N mínimo para detectar o efeito mínimo desejado.
2. **Confusão entre significância estatística e impacto de negócio:** o relatório separa os dois explicitamente.
3. **Decisão difícil quando p > 0.05 mas resultado é positivo:** análise bayesiana fornece "probabilidade de B ser melhor que A", muito mais acionável que p-valor.

Cobre testes de **conversão** (binário: converteu ou não) e de **métrica contínua** (receita média, tempo de sessão, etc).

## Estrutura

```
ab-test-analyzer/
├── src/
│   ├── sample_size.py        # Cálculo de amostra: conversão e contínua
│   ├── frequentist.py        # Z-test e t-test com IC
│   ├── bayesian.py           # Inferência bayesiana com Beta-Binomial
│   ├── srm.py                # Sample Ratio Mismatch check
│   └── reporting.py          # Relatório executivo
├── tests/
│   ├── test_sample_size.py
│   ├── test_frequentist.py
│   └── test_bayesian.py
├── notebooks/
│   ├── 01_planejamento.ipynb   # Antes de rodar o teste
│   ├── 02_analise_caso_real.ipynb  # Caso completo com dados sintéticos
│   └── 03_armadilhas_comuns.ipynb  # Peeking, multiple testing, SRM
├── data/
│   └── exemplo_teste.csv     # Dataset de exemplo
├── requirements.txt
└── README.md
```

## Como usar

```bash
git clone <repo>
cd ab-test-analyzer
pip install -r requirements.txt
pytest tests/
```

### Exemplo 1: planejar o tamanho da amostra

```python
from src.sample_size import sample_size_proporcao

# Quero detectar melhora de 10% para 12% (lift relativo de 20%) com
# 80% de poder e alfa 5%
n = sample_size_proporcao(
    p_baseline=0.10,
    p_esperado=0.12,
    alpha=0.05,
    power=0.80,
)
print(f"Tamanho por grupo: {n:,}")  # ~3.834
```

### Exemplo 2: analisar resultado

```python
from src.frequentist import teste_proporcao
from src.bayesian import bayes_beta_binomial

resultado_freq = teste_proporcao(
    sucessos_a=510, total_a=5000,
    sucessos_b=580, total_b=5000,
)
print(resultado_freq)
# z=2.32, p=0.020, lift=+13.7%, IC95% lift: [+2.2%, +25.2%]

resultado_bayes = bayes_beta_binomial(
    sucessos_a=510, total_a=5000,
    sucessos_b=580, total_b=5000,
)
print(resultado_bayes)
# Prob(B > A) = 98.9%, lift esperado = +13.7%, IC95% bayesiano [+1.9%, +25.6%]
```

### Exemplo 3: detectar SRM (sample ratio mismatch)

Quando os grupos têm tamanhos muito diferentes do esperado (ex: 50/50 mas chegou 45/55), o experimento pode estar enviesado por bug de randomização.

```python
from src.srm import checar_srm

resultado = checar_srm(n_a=4523, n_b=5477, ratio_esperado=0.50)
print(resultado)
# Chi-quadrado significativo! SRM detectado. Investigue antes de analisar.
```

## Metodologia

### Frequentista vs. Bayesiano — quando usar cada um

| Critério | Frequentista (z/t-test) | Bayesiano |
|---|---|---|
| Pergunta que responde | "Há evidência contra H0?" | "Qual a probabilidade de B ser melhor que A?" |
| Quando rodar | Decisão binária com risco controlado | Decisão de negócio com graus de confiança |
| Permite peeking? | Não | Sim (com cuidado) |
| Fácil de explicar | "p < 0.05 = significativo" | "Prob(B>A) = 98% = quase certeza" |
| Análise sequencial | Complica (precisa correção) | Natural |

Recomendação prática: **use os dois**. O frequentista dá rigor formal, o bayesiano dá comunicação clara para decisão de negócio.

### Por que não basta "B > A com p < 0.05"

1. **Diferença pode ser estatisticamente significativa e praticamente irrelevante:** com amostra de milhões, diferença de 0.1% vira p < 0.001.
2. **IC95% do lift conta a história melhor:** mostra a faixa plausível do impacto real.
3. **Verificar SRM antes de qualquer análise:** se os grupos vieram desbalanceados, a randomização falhou e qualquer conclusão é suspeita.

### Armadilhas que o projeto trata explicitamente

- **Peeking (espiar resultado antes da hora):** o módulo `sample_size` força o cálculo de N antes; o notebook 03 demonstra como peeking infla falso positivo.
- **Multiple testing:** se você compara 20 variantes contra controle, a chance de falso positivo explode. Notebook 03 mostra correção de Bonferroni.
- **Novelty effect:** efeitos de novidade somem em 1-2 semanas. Recomendação: rodar testes por no mínimo 1 ciclo de comportamento (geralmente 7-14 dias).
- **SRM:** módulo dedicado.

## O que esse projeto demonstra

- Domínio de estatística inferencial aplicada (frequentista E bayesiana).
- Tradução de pergunta de negócio em hipótese formal.
- Atenção às armadilhas comuns que diferenciam um analista júnior de um pleno.
- Código testado e reproduzível.

## Limitações e próximos passos

- Cobre A/B (2 variantes). Para testes multivariados, expandir com ANOVA + correções.
- Não cobre testes sequenciais (always-valid p-values, mSPRT) — útil para alta volume.
- Não cobre análise por segmento (CUPED, post-stratification).

## Stack
Python · numpy · scipy · statsmodels · matplotlib · pytest

---

*Projeto pessoal de portfolio. Dados sintéticos.*
