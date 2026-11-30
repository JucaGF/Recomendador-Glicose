"""Testes do avaliador cruzado dos planos (`avaliador_cruzado`).

Autores: Miguel Mochizuki Silva
"""

import numpy as np
import pandas as pd
import pytest

from glicose.avaliador_cruzado import (
    contrastes,
    d9_por_participante,
    entradas_dos_planos,
    otimismo,
)

BOOTSTRAP_PEQUENO = 200
N_PARTICIPANTES = 12


def planos_sinteticos() -> pd.DataFrame:
    """Planos de D9 e D8 de duas estratégias, com duas sementes do AG."""
    linhas = []
    for participante in range(N_PARTICIPANTES):
        for estrategia, sementes, rede, xgboost in (
            ("ag", (0, 1), 1000.0, 1500.0),
            ("habito", (None,), 3000.0 + 10 * participante, 3000.0),
            ("aleatoria", (0, 1), 2000.0, 2000.0),
        ):
            for semente in sementes:
                for dia in (8, 9):
                    for _ in range(3):
                        linhas.append(
                            {
                                "participante": participante,
                                "estrategia": estrategia,
                                "semente": semente,
                                "plano": 0,
                                "dia": dia,
                                "iauc": rede,
                                "iauc_xgboost": xgboost,
                            }
                        )
    return pd.DataFrame(linhas).astype({"semente": "Int64"})


def test_so_o_d9_entra_e_a_soma_e_das_tres_refeicoes_com_media_entre_sementes():
    d9 = d9_por_participante(planos_sinteticos())
    assert d9.loc[(0, "ag"), "rede"] == pytest.approx(3000.0)
    assert d9.loc[(0, "ag"), "xgboost"] == pytest.approx(4500.0)
    assert d9.loc[(3, "habito"), "rede"] == pytest.approx(9090.0)
    assert set(d9.index.get_level_values("estrategia")) == {"ag", "habito", "aleatoria"}


def test_contraste_do_ag_e_negativo_contra_o_habito_nos_dois_avaliadores():
    d9 = d9_por_participante(planos_sinteticos())
    tabela = contrastes(d9, BOOTSTRAP_PEQUENO, 0, ("habito", "aleatoria"))
    rede = tabela[(tabela["avaliador"] == "rede") & (tabela["referencia"] == "habito")].iloc[0]
    assert rede["diferenca"] < 0
    assert rede["menores"] == 1.0
    assert rede["ic_inferior"] <= rede["diferenca"] <= rede["ic_superior"]
    xgboost = tabela[(tabela["avaliador"] == "xgboost") & (tabela["referencia"] == "aleatoria")]
    assert xgboost.iloc[0]["diferenca"] == pytest.approx(-3 * 500.0)
    assert (tabela["p_holm"] >= tabela["p"] - 1e-12).all()


def test_otimismo_e_negativo_quando_a_rede_acha_o_plano_melhor_que_o_xgboost():
    medidas = otimismo(d9_por_participante(planos_sinteticos()))
    assert medidas["ag"] == pytest.approx(-1500.0)
    assert medidas["aleatoria"] == pytest.approx(0.0)


def test_entradas_refazem_a_glicose_de_base_e_os_minutos_ativos():
    resultados = pd.DataFrame({"participante": [1, 2, 1], "caminhada": [0.0, 30.0, 15.0]})
    perfis = pd.DataFrame({"participante": [1, 2], "glicose_jejum_cgm": [90.0, 110.0]})
    entradas = entradas_dos_planos(resultados, perfis)
    assert entradas["glicose_pre"].tolist() == [90.0, 110.0, 90.0]
    assert np.array_equal(entradas["minutos_ativos_60"], resultados["caminhada"])
