import pytest

from src.bayesian import bayes_beta_binomial


class TestBayesBetaBinomial:
    def test_b_claramente_melhor(self):
        r = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=700, total_b=5000
        )
        assert r.prob_b_melhor > 0.95
        assert r.lift_esperado > 0

    def test_a_claramente_melhor(self):
        r = bayes_beta_binomial(
            sucessos_a=700, total_a=5000, sucessos_b=500, total_b=5000
        )
        assert r.prob_b_melhor < 0.05
        assert r.lift_esperado < 0

    def test_grupos_iguais(self):
        r = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=500, total_b=5000
        )
        # Deve ficar próximo de 50%
        assert 0.40 < r.prob_b_melhor < 0.60

    def test_ic95_contem_zero_quando_grupos_iguais(self):
        r = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=500, total_b=5000
        )
        assert r.ic95_inf < 0 < r.ic95_sup

    def test_perda_esperada_e_positiva(self):
        r = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=600, total_b=5000
        )
        assert r.perda_esperada_se_lancar_b >= 0
        assert r.perda_esperada_se_manter_a >= 0

    def test_reproducibilidade(self):
        r1 = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=600, total_b=5000, seed=42
        )
        r2 = bayes_beta_binomial(
            sucessos_a=500, total_a=5000, sucessos_b=600, total_b=5000, seed=42
        )
        assert r1.prob_b_melhor == r2.prob_b_melhor

    def test_validacao_valores_negativos(self):
        with pytest.raises(ValueError):
            bayes_beta_binomial(
                sucessos_a=-1, total_a=5000, sucessos_b=600, total_b=5000
            )
