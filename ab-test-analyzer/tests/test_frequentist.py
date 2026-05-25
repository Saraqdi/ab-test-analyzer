import numpy as np
import pytest

from src.frequentist import teste_media, teste_proporcao


class TestTesteProporcao:
    def test_diferenca_clara_detecta_significancia(self):
        r = teste_proporcao(
            sucessos_a=500, total_a=5000, sucessos_b=700, total_b=5000
        )
        assert r.significativo
        assert r.p_value < 0.05

    def test_grupos_iguais_nao_detectam_diferenca(self):
        r = teste_proporcao(
            sucessos_a=500, total_a=5000, sucessos_b=505, total_b=5000
        )
        assert not r.significativo
        assert r.p_value > 0.05

    def test_lift_calculado_corretamente(self):
        r = teste_proporcao(
            sucessos_a=500, total_a=5000, sucessos_b=600, total_b=5000
        )
        # 12% vs 10% -> lift de +20%
        assert abs(r.lift_relativo - 0.20) < 0.001

    def test_ic_lift_contem_zero_quando_nao_significativo(self):
        r = teste_proporcao(
            sucessos_a=500, total_a=5000, sucessos_b=505, total_b=5000
        )
        assert r.ic_lift_inf < 0 < r.ic_lift_sup

    def test_validacao_sucessos_negativos(self):
        with pytest.raises(ValueError):
            teste_proporcao(
                sucessos_a=-1, total_a=5000, sucessos_b=600, total_b=5000
            )

    def test_validacao_sucessos_maior_que_total(self):
        with pytest.raises(ValueError):
            teste_proporcao(
                sucessos_a=6000, total_a=5000, sucessos_b=600, total_b=5000
            )


class TestTesteMedia:
    def test_diferenca_clara_detecta(self):
        rng = np.random.default_rng(42)
        a = rng.normal(100, 15, 500)
        b = rng.normal(110, 15, 500)
        r = teste_media(a, b)
        assert r.significativo

    def test_grupos_iguais(self):
        rng = np.random.default_rng(42)
        a = rng.normal(100, 15, 500)
        b = rng.normal(100, 15, 500)
        r = teste_media(a, b)
        # Pode ou não ser significativo por acaso, mas p deve ser alto
        assert r.p_value > 0.05

    def test_grupo_muito_pequeno_lanca_erro(self):
        with pytest.raises(ValueError):
            teste_media([1], [1, 2, 3])
