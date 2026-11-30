"""Testes da reotimização do AG com o XGBoost (`reotimizacao`).

Autores: Miguel Mochizuki Silva
"""

import numpy as np
import pandas as pd
import pytest

from glicose import simulador
from glicose.esquema import ENTRADA_SIMULADOR, conformar, dados_sinteticos
from glicose.reotimizacao import (
    ESTRATEGIAS,
    SimuladorXGBoost,
    comparar,
    d9_por_participante,
    treinar_xgboost,
)

N_PARTICIPANTES = 12
BOOTSTRAP_PEQUENO = 200


@pytest.fixture(scope="module")
def sinteticos():
    return dados_sinteticos(N_PARTICIPANTES, semente=0)


def test_xgboost_do_simulador_preve_dentro_do_piso_e_do_teto_do_treino(sinteticos):
    sim = treinar_xgboost(sinteticos["refeicoes"], sinteticos["perfis"])
    perfil = sinteticos["perfis"].iloc[0]
    refeicoes = conformar(
        sinteticos["refeicoes"][lambda t: t["participante"] == perfil["participante"]][
            list(ENTRADA_SIMULADOR)
        ],
        ENTRADA_SIMULADOR,
    )
    previsto = sim.prever(perfil, refeicoes)
    assert previsto.shape == (len(refeicoes),)
    assert previsto.min() >= simulador.IAUC_MINIMA
    assert previsto.max() <= sim.iauc_maxima
    extremo = sim.prever(perfil, refeicoes.assign(carbo=1e6, minutos_ativos_60=1e6))
    assert extremo.max() <= sim.iauc_maxima


def test_o_xgboost_so_treina_com_d1_a_d6(sinteticos):
    refeicoes = sinteticos["refeicoes"].copy()
    refeicoes.loc[refeicoes["dia"] > 6, "iauc_dexcom"] = 1e9
    sim = treinar_xgboost(refeicoes, sinteticos["perfis"])
    assert isinstance(sim, SimuladorXGBoost)
    assert sim.iauc_maxima < 1e9


def planos_sinteticos() -> pd.DataFrame:
    linhas = []
    for participante in range(N_PARTICIPANTES):
        for estrategia, rede, xgboost in (
            (ESTRATEGIAS[0], 3000.0, 2000.0),
            (ESTRATEGIAS[1], 4000.0, 2500.0),
        ):
            for semente in (0, 1):
                linhas.append(
                    {
                        "participante": participante,
                        "estrategia": estrategia,
                        "semente": semente,
                        "d9_rede": rede + 10 * semente,
                        "d9_xgboost": xgboost,
                    }
                )
    return pd.DataFrame(linhas)


def cruzado_sintetico() -> pd.DataFrame:
    indice = pd.MultiIndex.from_product(
        [range(N_PARTICIPANTES), ["ag", "menos_carbo_caminhada", "habito"]],
        names=["participante", "estrategia"],
    )
    return pd.DataFrame({"rede": 2500.0, "xgboost": 3000.0}, index=indice)


def test_media_entre_sementes_e_nomes_dos_avaliadores():
    d9 = d9_por_participante(planos_sinteticos())
    assert d9.loc[(0, ESTRATEGIAS[0]), "rede"] == pytest.approx(3005.0)
    assert d9.loc[(0, ESTRATEGIAS[0]), "xgboost"] == pytest.approx(2000.0)


def test_comparar_poe_o_juiz_certo_em_cada_contraste():
    d9, contrastes = comparar(
        planos_sinteticos(), cruzado_sintetico(), bootstrap=BOOTSTRAP_PEQUENO, semente=0
    )
    assert {"ag_xgboost", "ag"} <= set(d9.index.get_level_values("estrategia"))
    pegar = lambda avaliador, referencia: contrastes[  # noqa: E731
        (contrastes["avaliador"] == avaliador) & (contrastes["referencia"] == referencia)
    ].iloc[0]
    # Pelo XGBoost, o plano guiado por ele é melhor que o da rede. Pela rede, é pior.
    assert pegar("xgboost", "ag")["diferenca"] == pytest.approx(-1000.0)
    assert pegar("rede", "ag")["diferenca"] == pytest.approx(505.0)
    assert pegar("xgboost", "aleatoria_xgboost")["diferenca"] == pytest.approx(-500.0)
    assert np.all(contrastes["ic_inferior"] <= contrastes["ic_superior"])
    assert (contrastes["p_holm"] >= contrastes["p"] - 1e-12).all()
