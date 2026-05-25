"""
Análise frequentista de testes A/B.

Implementa:
- Z-test para diferença de proporções (binário/conversão).
- T-test (Welch) para diferença de médias (contínua).
- Intervalo de confiança para o lift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportions_ztest,
)


@dataclass
class ResultadoTeste:
    """Resultado padronizado de um teste A/B."""

    metrica_a: float
    metrica_b: float
    diff_absoluto: float
    lift_relativo: float
    ic_lift_inf: float
    ic_lift_sup: float
    statistic: float
    p_value: float
    significativo: bool
    alpha: float
    n_a: int
    n_b: int

    def resumo(self) -> str:
        sig = "✓ SIGNIFICATIVO" if self.significativo else "✗ não significativo"
        return (
            f"=== Resultado ===\n"
            f"Métrica A:        {self.metrica_a:.4f} (n={self.n_a:,})\n"
            f"Métrica B:        {self.metrica_b:.4f} (n={self.n_b:,})\n"
            f"Diferença abs:    {self.diff_absoluto:+.4f}\n"
            f"Lift relativo:    {self.lift_relativo:+.2%}\n"
            f"IC95% do lift:    [{self.ic_lift_inf:+.2%}, {self.ic_lift_sup:+.2%}]\n"
            f"Estatística:      {self.statistic:.3f}\n"
            f"p-valor:          {self.p_value:.4f}\n"
            f"Conclusão:        {sig} (alfa={self.alpha})"
        )


def teste_proporcao(
    sucessos_a: int,
    total_a: int,
    sucessos_b: int,
    total_b: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ResultadoTeste:
    """
    Z-test para diferença entre duas proporções.

    Args:
        sucessos_a / total_a: conversões e total do grupo A (controle).
        sucessos_b / total_b: conversões e total do grupo B (variante).
        alpha: nível de significância.
        alternative: "two-sided", "larger", "smaller".

    Returns:
        ResultadoTeste com todos os números necessários para reportar.
    """
    _validar_contagens(sucessos_a, total_a, sucessos_b, total_b)

    p_a = sucessos_a / total_a
    p_b = sucessos_b / total_b
    diff = p_b - p_a
    lift = diff / p_a if p_a > 0 else float("inf")

    z, p_value = proportions_ztest(
        count=[sucessos_b, sucessos_a],
        nobs=[total_b, total_a],
        alternative=alternative,
    )

    # IC para a diferença de proporções (método Newcombe)
    ic_inf, ic_sup = confint_proportions_2indep(
        sucessos_b, total_b, sucessos_a, total_a,
        method="newcomb", compare="diff", alpha=alpha,
    )
    # Converter IC absoluto em IC do lift relativo
    ic_lift_inf = ic_inf / p_a if p_a > 0 else 0
    ic_lift_sup = ic_sup / p_a if p_a > 0 else 0

    return ResultadoTeste(
        metrica_a=p_a,
        metrica_b=p_b,
        diff_absoluto=diff,
        lift_relativo=lift,
        ic_lift_inf=ic_lift_inf,
        ic_lift_sup=ic_lift_sup,
        statistic=z,
        p_value=p_value,
        significativo=p_value < alpha,
        alpha=alpha,
        n_a=total_a,
        n_b=total_b,
    )


def teste_media(
    valores_a: np.ndarray,
    valores_b: np.ndarray,
    alpha: float = 0.05,
    equal_var: bool = False,
) -> ResultadoTeste:
    """
    T-test de Welch para diferença de médias.

    Welch é robusto a variâncias desiguais — preferível ao Student's t.
    """
    valores_a = np.asarray(valores_a)
    valores_b = np.asarray(valores_b)

    if len(valores_a) < 2 or len(valores_b) < 2:
        raise ValueError("Cada grupo precisa de pelo menos 2 observações.")

    mean_a = valores_a.mean()
    mean_b = valores_b.mean()
    diff = mean_b - mean_a
    lift = diff / mean_a if mean_a != 0 else float("inf")

    t_stat, p_value = stats.ttest_ind(valores_b, valores_a, equal_var=equal_var)

    # IC para diferença de médias
    var_a = valores_a.var(ddof=1)
    var_b = valores_b.var(ddof=1)
    se = np.sqrt(var_a / len(valores_a) + var_b / len(valores_b))

    # Graus de liberdade de Welch-Satterthwaite
    df = (var_a / len(valores_a) + var_b / len(valores_b)) ** 2 / (
        (var_a / len(valores_a)) ** 2 / (len(valores_a) - 1)
        + (var_b / len(valores_b)) ** 2 / (len(valores_b) - 1)
    )

    t_crit = stats.t.ppf(1 - alpha / 2, df=df)
    ic_inf = diff - t_crit * se
    ic_sup = diff + t_crit * se

    return ResultadoTeste(
        metrica_a=mean_a,
        metrica_b=mean_b,
        diff_absoluto=diff,
        lift_relativo=lift,
        ic_lift_inf=ic_inf / mean_a if mean_a != 0 else 0,
        ic_lift_sup=ic_sup / mean_a if mean_a != 0 else 0,
        statistic=t_stat,
        p_value=p_value,
        significativo=p_value < alpha,
        alpha=alpha,
        n_a=len(valores_a),
        n_b=len(valores_b),
    )


def _validar_contagens(sa: int, ta: int, sb: int, tb: int):
    """Validações comuns."""
    if min(sa, ta, sb, tb) < 0:
        raise ValueError("Contagens não podem ser negativas.")
    if sa > ta or sb > tb:
        raise ValueError("Sucessos não podem exceder total.")
    if ta == 0 or tb == 0:
        raise ValueError("Total de cada grupo deve ser > 0.")
