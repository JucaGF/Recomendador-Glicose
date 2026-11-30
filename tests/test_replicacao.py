"""Testes da réplica do artigo do CGMacros (`replicacao`).

Autores: Miguel Mochizuki Silva
"""

import numpy as np
import pandas as pd
import pytest

from glicose import replicacao
from glicose.replicacao import (
    ATRIBUTOS_ARTIGO,
    acrescentar_historico_proprio,
    avaliar,
    avaliar_conhecida,
    cafes_do_participante,
    contexto,
    homa_ir,
    loso,
    metricas,
    teto_do_mesmo_shake,
)

BOOTSTRAP_PEQUENO = 200
PASSO_DO_SENSOR = 15


def tabela_de_um_participante(semente: int = 0, apos_a_refeicao: float | None = None):
    """Três dias com leituras a cada 15 min e um café às 8h do dia 2, com glicose constante."""
    gerador = np.random.default_rng(semente)
    instantes = pd.date_range("2020-05-01", periods=3 * 24 * 4, freq=f"{PASSO_DO_SENSOR}min")
    leituras = pd.Series(gerador.integers(90, 180, len(instantes)).astype(float), index=instantes)
    inicio = pd.Timestamp("2020-05-02 08:00")
    leituras[inicio : inicio + pd.Timedelta(minutes=135)] = 100.0
    if apos_a_refeicao is not None:
        leituras[inicio + pd.Timedelta(minutes=15) :] = apos_a_refeicao
    grade = pd.date_range(instantes[0], instantes[-1], freq="min")
    glicose = leituras.reindex(grade).interpolate(method="time")
    tabela = pd.DataFrame({"libre": glicose, "dexcom": glicose}, index=grade)
    tabela["mets"] = 1.0
    tabela["fc"] = 60.0
    tabela["refeicao"] = None
    tabela.loc[inicio, "refeicao"] = "cafe"
    for macro in replicacao.MACROS:
        tabela[macro] = 30.0
    return tabela, inicio


def cafes_sinteticos(n_participantes: int = 12, por_pessoa: int = 6) -> pd.DataFrame:
    gerador = np.random.default_rng(0)
    linhas = []
    for pessoa in range(n_participantes):
        nivel = gerador.normal(0, 1)
        for i in range(por_pessoa):
            carbo = gerador.uniform(20, 90)
            iauc = 40 * carbo + 800 * nivel + gerador.normal(0, 300)
            linhas.append(
                {
                    "participante": pessoa,
                    "inicio": pd.Timestamp("2020-05-01") + pd.Timedelta(days=i),
                    "base": 100 + 10 * nivel,
                    "carbo": carbo,
                    "proteina": gerador.uniform(5, 40),
                    "gordura": gerador.uniform(5, 40),
                    "fibra": gerador.uniform(0, 8),
                    "iauc": iauc,
                    "auc": iauc + 12000,
                    **{c: gerador.normal() for c in ATRIBUTOS_ARTIGO[5:]},
                }
            )
    cafes = pd.DataFrame(linhas)
    for coluna in ("dexcom_base", "hist_media", "hist_dp", "hist_min", "tendencia_30min"):
        cafes[coluna] = gerador.normal(size=len(cafes))
    for coluna in ("fc_hora", "fc_24h", "mets_hora", "horario", "riqueza"):
        cafes[coluna] = gerador.normal(size=len(cafes))
    return acrescentar_historico_proprio(cafes)


def test_homa_ir_segue_a_formula_com_glicose_em_mg_dl():
    resultado = homa_ir(pd.Series([10.0]), pd.Series([81.0]))
    assert resultado.iloc[0] == pytest.approx(2.0)


def test_cafe_de_glicose_constante_tem_iauc_zero_e_auc_do_retangulo():
    tabela, _ = tabela_de_um_participante()
    cafes = cafes_do_participante(1, tabela)
    assert len(cafes) == 1
    assert cafes.loc[0, "base"] == 100.0
    assert cafes.loc[0, "iauc"] == pytest.approx(0.0)
    assert cafes.loc[0, "auc"] == pytest.approx(100.0 * 120)


def test_contexto_nao_enxerga_nada_depois_da_refeicao():
    tabela_a, inicio = tabela_de_um_participante(apos_a_refeicao=100.0)
    tabela_b, _ = tabela_de_um_participante(apos_a_refeicao=250.0)
    tabela_b.loc[inicio:, ["mets", "fc"]] = 99.0
    lidas = [
        {
            "libre": replicacao.leitura.leituras_nativas(t["libre"]),
            "dexcom": replicacao.leitura.leituras_nativas(t["dexcom"]),
        }
        for t in (tabela_a, tabela_b)
    ]
    esperado = pd.Series(contexto(tabela_a, lidas[0], inicio))
    obtido = pd.Series(contexto(tabela_b, lidas[1], inicio))
    pd.testing.assert_series_equal(esperado, obtido)
    # As tabelas diferem depois da refeição, então a igualdade acima não é trivial.
    depois = inicio + pd.Timedelta(hours=1)
    assert tabela_a.loc[depois, "libre"] != tabela_b.loc[depois, "libre"]
    assert not esperado.drop("dexcom_base").isna().any()


def test_loso_nunca_treina_com_o_participante_que_esta_prevendo():
    cafes = cafes_sinteticos()
    treinos = []

    class Espiao:
        def fit(self, atributos, alvo):
            treinos.append(set(cafes.loc[atributos.index, "participante"]))
            self.media = alvo.mean()
            return self

        def predict(self, atributos):
            return np.full(len(atributos), self.media)

    previsao = loso(cafes[ATRIBUTOS_ARTIGO], cafes["iauc"], cafes["participante"], Espiao)
    assert len(previsao) == len(cafes)
    assert len(treinos) == cafes["participante"].nunique()
    for treino, pessoa in zip(treinos, sorted(cafes["participante"].unique()), strict=True):
        assert pessoa not in treino
        assert len(treino) == cafes["participante"].nunique() - 1


def test_metricas_de_previsao_perfeita_valem_um_e_erro_zero():
    cafes = cafes_sinteticos()
    resultado = metricas(cafes, "iauc", cafes["iauc"].to_numpy())
    assert resultado["pearson"] == pytest.approx(1.0)
    assert resultado["spearman_dentro"] == pytest.approx(1.0)
    assert resultado["mae"] == pytest.approx(0.0)


def test_historico_proprio_so_usa_cafes_anteriores():
    cafes = pd.DataFrame(
        {
            "participante": [1, 1, 1, 2],
            "inicio": pd.to_datetime(["2020-05-03", "2020-05-01", "2020-05-02", "2020-05-01"]),
            "iauc": [30.0, 10.0, 20.0, 99.0],
            "auc": [3.0, 1.0, 2.0, 9.0],
        }
    )
    resultado = acrescentar_historico_proprio(cafes)
    pessoa = resultado[resultado["participante"] == 1]
    assert pessoa["n_anteriores"].tolist() == [0, 1, 2]
    assert np.isnan(pessoa["anterior_iauc"].iloc[0])
    assert pessoa["anterior_iauc"].tolist()[1:] == [10.0, 15.0]


def test_teto_do_mesmo_shake_acha_os_pares_e_a_correlacao_perfeita():
    base = pd.DataFrame(
        {
            "participante": np.repeat([1, 2, 3], 2),
            "carbo": np.repeat([66.0, 24.0, 66.0], 2),
            "proteina": 22.0,
            "gordura": 11.0,
            "fibra": 0.0,
            "iauc": [100.0, 100.0, 300.0, 300.0, 500.0, 500.0],
        }
    )
    base["auc"] = base["iauc"]
    teto = teto_do_mesmo_shake(base)
    assert set(teto["alvo"]) == {"auc", "iauc"}
    assert (teto["pares"] == 3).all()
    assert teto["correlacao"].min() == pytest.approx(1.0)
    assert teto["diferenca_absoluta"].max() == pytest.approx(0.0)


def test_avaliar_gera_os_contrastes_e_o_holm_nunca_fica_abaixo_do_p():
    cafes = cafes_sinteticos()
    resultados, contrastes = avaliar(cafes, bootstrap=BOOTSTRAP_PEQUENO, semente=0)
    assert set(resultados["alvo"]) == {"auc", "iauc"}
    assert "artigo" in set(resultados["conjunto"])
    assert (contrastes["conjunto"] != "artigo").all()
    assert (contrastes["p_holm"] >= contrastes["p"] - 1e-12).all()
    assert (contrastes["ic_inferior"] <= contrastes["ic_superior"]).all()


def test_pessoa_conhecida_avalia_so_cafes_com_historico():
    cafes = cafes_sinteticos(por_pessoa=6)
    resultado = avaliar_conhecida(cafes, bootstrap=BOOTSTRAP_PEQUENO, semente=0)
    assert set(resultado["modelo"]) == {"artigo", "+ histórico da pessoa"}
    contrastes = resultado.dropna(subset=["diferenca_mae"])
    assert len(contrastes) == 2
