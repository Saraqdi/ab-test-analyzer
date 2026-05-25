"""
Análise bayesiana de testes A/B com modelo Beta-Binomial.

Para conversão (binário), o modelo conjugado Beta-Binomial é simples,
rápido e dá resultado intuitivo: "qual a probabilidade de B ser melhor
que A?".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class ResultadoBayesiano:
    """Resultado de análise bayesiana de proporção."""

    prob_b_melhor: float
    lift_esperado: float
    ic95_inf: float
    ic95_sup: float
    perda_esperada_se_lancar_b: float
    perda_esperada_se_manter_a: float
    n_a: int
    n_b: int

    def resumo(self) -> str:
        decisao = self._recomendar()
        return (
            f"=== Resultado Bayesiano ===\n"
            f"P(B > A):                          {self.prob_b_melhor:.1%}\n"
            f"Lift esperado:                     {self.lift_esperado:+.2%}\n"
            f"IC95% bayesiano do lift:           [{self.ic95_inf:+.2%}, {self.ic95_sup:+.2%}]\n"
            f"Perda esperada se lançar B:        {self.perda_esperada_se_lancar_b:.4f}\n"
            f"Perda esperada se manter A:        {self.perda_esperada_se_manter_a:.4f}\n"
            f"\nRecomendação: {decisao}"
        )

    def _recomendar(self) -> str:
        if self.prob_b_melhor >= 0.95:
            return "Lançar B (alta certeza)"
        if self.prob_b_melhor <= 0.05:
            return "Manter A (alta certeza de que B é pior)"
        if 0.85 <= self.prob_b_melhor < 0.95:
            return "B parece melhor, mas considere mais dados ou perda esperada"
        if 0.05 < self.prob_b_melhor <= 0.15:
            return "A parece melhor, mas considere mais dados"
        return "Resultado inconclusivo — colete mais dados"


def bayes_beta_binomial(
    sucessos_a: int,
    total_a: int,
    sucessos_b: int,
    total_b: int,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    n_amostras: int = 100_000,
    seed: int = 42,
) -> ResultadoBayesiano:
    """
    Análise bayesiana de duas proporções usando Beta-Binomial conjugado.

    Args:
        sucessos_a / total_a: dados do grupo A.
        sucessos_b / total_b: dados do grupo B.
        prior_alpha, prior_beta: prior Beta (default Beta(1,1) = uniforme).
        n_amostras: amostras da posterior para Monte Carlo.
        seed: semente para reprodutibilidade.

    Returns:
        ResultadoBayesiano com P(B>A), lift esperado, IC e perda esperada.
    """
    if min(sucessos_a, total_a, sucessos_b, total_b) < 0:
        raise ValueError("Valores não podem ser negativos.")
    if sucessos_a > total_a or sucessos_b > total_b:
        raise ValueError("Sucessos não podem exceder total.")

    # Posteriors são Beta(prior_alpha + sucessos, prior_beta + falhas)
    alpha_a = prior_alpha + sucessos_a
    beta_a = prior_beta + (total_a - sucessos_a)
    alpha_b = prior_alpha + sucessos_b
    beta_b = prior_beta + (total_b - sucessos_b)

    rng = np.random.default_rng(seed)
    amostras_a = stats.beta.rvs(alpha_a, beta_a, size=n_amostras, random_state=rng)
    amostras_b = stats.beta.rvs(alpha_b, beta_b, size=n_amostras, random_state=rng)

    # P(B > A)
    prob_b_melhor = float((amostras_b > amostras_a).mean())

    # Distribuição do lift relativo
    lift_amostras = (amostras_b - amostras_a) / amostras_a
    lift_esperado = float(np.mean(lift_amostras))
    ic95_inf = float(np.percentile(lift_amostras, 2.5))
    ic95_sup = float(np.percentile(lift_amostras, 97.5))

    # Perda esperada: quanto perdemos em média se tomarmos decisão errada
    # Se lançarmos B mas A era melhor, perdemos (A - B) onde A > B
    perda_lancar_b = float(np.maximum(amostras_a - amostras_b, 0).mean())
    # Se mantermos A mas B era melhor, perdemos (B - A) onde B > A
    perda_manter_a = float(np.maximum(amostras_b - amostras_a, 0).mean())

    return ResultadoBayesiano(
        prob_b_melhor=prob_b_melhor,
        lift_esperado=lift_esperado,
        ic95_inf=ic95_inf,
        ic95_sup=ic95_sup,
        perda_esperada_se_lancar_b=perda_lancar_b,
        perda_esperada_se_manter_a=perda_manter_a,
        n_a=total_a,
        n_b=total_b,
    )
