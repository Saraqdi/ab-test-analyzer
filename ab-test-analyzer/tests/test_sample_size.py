import pytest

from src.sample_size import (
    mde_proporcao,
    sample_size_media,
    sample_size_proporcao,
)


class TestSampleSizeProporcao:
    def test_caso_padrao_retorna_inteiro_positivo(self):
        n = sample_size_proporcao(p_baseline=0.10, p_esperado=0.12)
        assert isinstance(n, int)
        assert n > 0

    def test_diferenca_menor_exige_mais_amostra(self):
        n_grande = sample_size_proporcao(p_baseline=0.10, p_esperado=0.11)
        n_pequena = sample_size_proporcao(p_baseline=0.10, p_esperado=0.20)
        assert n_grande > n_pequena

    def test_poder_maior_exige_mais_amostra(self):
        n_80 = sample_size_proporcao(p_baseline=0.10, p_esperado=0.12, power=0.80)
        n_95 = sample_size_proporcao(p_baseline=0.10, p_esperado=0.12, power=0.95)
        assert n_95 > n_80

    def test_alfa_menor_exige_mais_amostra(self):
        n_05 = sample_size_proporcao(p_baseline=0.10, p_esperado=0.12, alpha=0.05)
        n_01 = sample_size_proporcao(p_baseline=0.10, p_esperado=0.12, alpha=0.01)
        assert n_01 > n_05

    def test_proporcoes_iguais_lanca_erro(self):
        with pytest.raises(ValueError, match="iguais"):
            sample_size_proporcao(p_baseline=0.10, p_esperado=0.10)

    def test_proporcao_fora_do_intervalo_lanca_erro(self):
        with pytest.raises(ValueError):
            sample_size_proporcao(p_baseline=0.0, p_esperado=0.12)
        with pytest.raises(ValueError):
            sample_size_proporcao(p_baseline=0.10, p_esperado=1.5)


class TestSampleSizeMedia:
    def test_caso_padrao(self):
        n = sample_size_media(
            media_baseline=100, media_esperada=105, desvio_padrao=20
        )
        assert n > 0

    def test_desvio_maior_exige_mais_amostra(self):
        n_baixo = sample_size_media(
            media_baseline=100, media_esperada=105, desvio_padrao=10
        )
        n_alto = sample_size_media(
            media_baseline=100, media_esperada=105, desvio_padrao=30
        )
        assert n_alto > n_baixo

    def test_desvio_zero_ou_negativo_lanca_erro(self):
        with pytest.raises(ValueError):
            sample_size_media(
                media_baseline=100, media_esperada=105, desvio_padrao=0
            )


class TestMDE:
    def test_retorna_estrutura_esperada(self):
        r = mde_proporcao(p_baseline=0.10, n_por_grupo=10000)
        for chave in ["mde_absoluto", "mde_relativo", "p_detectavel"]:
            assert chave in r

    def test_mais_amostra_detecta_efeito_menor(self):
        r1 = mde_proporcao(p_baseline=0.10, n_por_grupo=5000)
        r2 = mde_proporcao(p_baseline=0.10, n_por_grupo=50000)
        assert r2["mde_absoluto"] < r1["mde_absoluto"]
