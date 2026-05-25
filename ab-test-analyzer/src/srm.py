"""
Sample Ratio Mismatch (SRM) check.

SRM acontece quando os tamanhos observados dos grupos diferem
significativamente do esperado pela randomização. Causas comuns:

- Bug no sistema de bucketing (ex: usuário caindo no grupo errado).
- Bot/crawler contaminando um lado mais que o outro.
- Filtro aplicado depois da randomização (ex: "só clientes ativos").

Se houver SRM, qualquer análise do teste é suspeita. SEMPRE
verifique antes de analisar a métrica.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy import stats


@dataclass
class ResultadoSRM:
    n_a: int
    n_b: int
    ratio_observado: float
    ratio_esperado: float
    chi_quadrado: float
    p_value: float
    tem_srm: bool
    alpha: float

    def resumo(self) -> str:
        status = "⚠ SRM DETECTADO" if self.tem_srm else "✓ sem SRM"
        return (
            f"=== SRM Check ===\n"
            f"Tamanhos:           A={self.n_a:,} | B={self.n_b:,}\n"
            f"Ratio observado:    {self.ratio_observado:.4f}\n"
            f"Ratio esperado:     {self.ratio_esperado:.4f}\n"
            f"Chi-quadrado:       {self.chi_quadrado:.3f}\n"
            f"p-valor:            {self.p_value:.4f}\n"
            f"Status:             {status}"
        )


def checar_srm(
    n_a: int,
    n_b: int,
    ratio_esperado: float = 0.50,
    alpha: float = 0.001,
) -> ResultadoSRM:
    """
    Testa se a divisão entre A e B é compatível com o ratio esperado.

    Usa qui-quadrado de aderência. Alfa pequeno (0.001) porque queremos
    detectar SRM, não pequenos desbalanceamentos aleatórios.

    Args:
        n_a, n_b: tamanho observado dos grupos.
        ratio_esperado: proporção esperada do grupo A (default 50%).
        alpha: nível de significância para acionar alerta de SRM.

    Returns:
        ResultadoSRM com indicador de problema.
    """
    if n_a < 0 or n_b < 0:
        raise ValueError("Tamanhos não podem ser negativos.")
    if (n_a + n_b) == 0:
        raise ValueError("Total não pode ser zero.")
    if not (0 < ratio_esperado < 1):
        raise ValueError("Ratio esperado deve estar entre 0 e 1.")

    total = n_a + n_b
    esperado_a = total * ratio_esperado
    esperado_b = total * (1 - ratio_esperado)

    chi2 = ((n_a - esperado_a) ** 2 / esperado_a) + (
        (n_b - esperado_b) ** 2 / esperado_b
    )
    p_value = 1 - stats.chi2.cdf(chi2, df=1)

    return ResultadoSRM(
        n_a=n_a,
        n_b=n_b,
        ratio_observado=n_a / total,
        ratio_esperado=ratio_esperado,
        chi_quadrado=chi2,
        p_value=p_value,
        tem_srm=p_value < alpha,
        alpha=alpha,
    )
