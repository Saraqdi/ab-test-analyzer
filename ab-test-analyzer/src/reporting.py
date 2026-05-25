"""
Relatório executivo que combina SRM + frequentista + bayesiano.

Serve como interface unificada para apresentar resultado de teste A/B
de forma legível para decisão de negócio.
"""
from __future__ import annotations

from src.bayesian import bayes_beta_binomial
from src.frequentist import teste_proporcao
from src.srm import checar_srm


def relatorio_completo(
    sucessos_a: int,
    total_a: int,
    sucessos_b: int,
    total_b: int,
    alpha: float = 0.05,
    ratio_esperado: float = 0.50,
) -> str:
    """
    Gera relatório completo de um teste A/B binário.

    Sequência:
    1. SRM check (sempre primeiro)
    2. Análise frequentista
    3. Análise bayesiana
    4. Recomendação consolidada
    """
    srm = checar_srm(total_a, total_b, ratio_esperado=ratio_esperado)
    freq = teste_proporcao(sucessos_a, total_a, sucessos_b, total_b, alpha=alpha)
    bayes = bayes_beta_binomial(sucessos_a, total_a, sucessos_b, total_b)

    partes = []
    partes.append("=" * 60)
    partes.append("RELATÓRIO DE TESTE A/B")
    partes.append("=" * 60)
    partes.append("")

    partes.append("1. VERIFICAÇÃO DE INTEGRIDADE (SRM)")
    partes.append("-" * 60)
    partes.append(srm.resumo())
    partes.append("")

    if srm.tem_srm:
        partes.append("⚠️  ATENÇÃO: SRM detectado. As análises abaixo são")
        partes.append("    INFORMATIVAS, mas DECISÃO NÃO DEVE SER TOMADA")
        partes.append("    sem antes investigar a causa do desbalanceamento.")
        partes.append("")

    partes.append("2. ANÁLISE FREQUENTISTA")
    partes.append("-" * 60)
    partes.append(freq.resumo())
    partes.append("")

    partes.append("3. ANÁLISE BAYESIANA")
    partes.append("-" * 60)
    partes.append(bayes.resumo())
    partes.append("")

    partes.append("4. SÍNTESE")
    partes.append("-" * 60)
    partes.append(_sintetizar(freq, bayes, srm))

    return "\n".join(partes)


def _sintetizar(freq, bayes, srm) -> str:
    """Gera recomendação textual baseada nos três resultados."""
    if srm.tem_srm:
        return (
            "Investigue SRM antes de qualquer decisão. Verifique:\n"
            "- Sistema de bucketing está correto?\n"
            "- Algum filtro foi aplicado pós-randomização?\n"
            "- Crawlers/bots concentrados em um grupo?"
        )

    p_b_melhor = bayes.prob_b_melhor
    significativo = freq.significativo
    lift = bayes.lift_esperado

    if significativo and p_b_melhor >= 0.95 and lift > 0:
        return (
            f"✓ LANÇAR B. Significância frequentista (p={freq.p_value:.4f}) e\n"
            f"  alta probabilidade bayesiana ({p_b_melhor:.1%}) de B ser melhor.\n"
            f"  Impacto esperado: lift de {lift:+.1%}."
        )

    if not significativo and abs(lift) < 0.02:
        return (
            "✗ MANTER A. Nem o teste frequentista nem a análise bayesiana\n"
            "  mostram evidência clara, e o lift estimado é pequeno (< 2%).\n"
            "  Não vale a pena lançar."
        )

    if not significativo and p_b_melhor >= 0.85:
        return (
            f"? INCONCLUSIVO mas promissor. Frequentista não acusa significância\n"
            f"  (p={freq.p_value:.4f}), mas bayesiano sugere probabilidade de\n"
            f"  {p_b_melhor:.1%} de B ser melhor. Considere coletar mais dados\n"
            f"  ou usar perda esperada para decidir."
        )

    if significativo and lift < 0:
        return (
            f"⚠ B é PIOR que A com significância estatística. Não lançar.\n"
            f"  Perda esperada se lançasse: {bayes.perda_esperada_se_lancar_b:.4f}."
        )

    return (
        "? Resultado ambíguo. Recomenda-se coletar mais dados antes da\n"
        "  decisão final, ou apresentar ambas as análises para o time."
    )
