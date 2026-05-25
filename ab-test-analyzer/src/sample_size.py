"""
Cálculo de tamanho de amostra para testes A/B.

Cobre dois casos:
1. Métrica de proporção (conversão, taxa de clique).
2. Métrica contínua (receita média, tempo de sessão).

Princípio: calcular ANTES de rodar o teste, não depois. Sem amostra
adequada, qualquer resultado é suspeito.
"""
from __future__ import annotations

import math

from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize


def sample_size_proporcao(
    p_baseline: float,
    p_esperado: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> int:
    """
    Tamanho mínimo por grupo para detectar diferença entre duas proporções.

    Args:
        p_baseline: taxa de conversão atual (controle).
        p_esperado: taxa de conversão esperada da variante.
        alpha: nível de significância (default 5%).
        power: poder estatístico desejado (default 80%).
        alternative: "two-sided", "larger" ou "smaller".

    Returns:
        Tamanho de amostra MÍNIMO por grupo (arredondado para cima).

    Raises:
        ValueError: se as proporções estão fora de [0, 1] ou são iguais.
    """
    if not (0 < p_baseline < 1) or not (0 < p_esperado < 1):
        raise ValueError("Proporções devem estar entre 0 e 1.")
    if p_baseline == p_esperado:
        raise ValueError("p_baseline e p_esperado não podem ser iguais.")

    effect_size = proportion_effectsize(p_esperado, p_baseline)
    analysis = NormalIndPower()
    n = analysis.solve_power(
        effect_size=abs(effect_size),
        alpha=alpha,
        power=power,
        alternative=alternative,
    )
    return math.ceil(n)


def sample_size_media(
    media_baseline: float,
    media_esperada: float,
    desvio_padrao: float,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> int:
    """
    Tamanho mínimo por grupo para detectar diferença entre duas médias.

    Args:
        media_baseline: média atual (controle).
        media_esperada: média esperada na variante.
        desvio_padrao: desvio padrão estimado da métrica.
        alpha: nível de significância.
        power: poder estatístico.
        alternative: "two-sided", "larger" ou "smaller".

    Returns:
        Tamanho mínimo por grupo.
    """
    if desvio_padrao <= 0:
        raise ValueError("Desvio padrão deve ser positivo.")
    if media_baseline == media_esperada:
        raise ValueError("Médias não podem ser iguais.")

    effect_size = abs(media_esperada - media_baseline) / desvio_padrao  # Cohen's d
    analysis = TTestIndPower()
    n = analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        alternative=alternative,
    )
    return math.ceil(n)


def mde_proporcao(
    p_baseline: float,
    n_por_grupo: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """
    Minimum Detectable Effect: dado o N disponível, qual o menor lift detectável?

    Útil quando o tráfego é fixo (ex: "só temos 10k visitantes por semana").

    Returns:
        dict com mde_absoluto (pontos percentuais) e mde_relativo (% de lift).
    """
    analysis = NormalIndPower()
    effect_size = analysis.solve_power(
        nobs1=n_por_grupo, alpha=alpha, power=power, alternative="two-sided"
    )

    # Converter de effect size de volta para diferença de proporção
    # Aproximação válida para p próximo de 0.5; para extremos usar
    # busca numérica
    # effect_size = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    # Resolvendo para p2 dado p1 e effect_size:
    asin_p1 = math.asin(math.sqrt(p_baseline))
    p_detectavel = math.sin(asin_p1 + effect_size / 2) ** 2

    diff_absoluto = p_detectavel - p_baseline
    diff_relativo = diff_absoluto / p_baseline

    return {
        "p_baseline": p_baseline,
        "n_por_grupo": n_por_grupo,
        "mde_absoluto": round(diff_absoluto, 4),
        "mde_relativo": round(diff_relativo, 3),
        "p_detectavel": round(p_detectavel, 4),
    }
