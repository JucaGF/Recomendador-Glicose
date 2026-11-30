"""Testes da qualidade da decisão do simulador (`decisao`).

Autores: Miguel Mochizuki Silva
"""

import numpy as np
import pandas as pd
import pytest

from glicose.baselines_modelo import ALVO
from glicose.decisao import (
    DIFERENCA_GRANDE,
    analisar,
    conjuntos_de_decisao,
    ic_media,
    ic_razao,
    medidas_do_conjunto,
)

BOOTSTRAP_PEQUENO = 200
MEDIDO = np.array([3000.0, 1000.0, 2000.0])


def test_previsao_perfeita_acerta_todos_os_pares_e_nao_tem_regret():
    medidas = medidas_do_conjunto(MEDIDO, MEDIDO * 1.5, 0.0)
    assert medidas["pares"] == 3
    assert medidas["credito"] == pytest.approx(3.0)
    assert medidas["top1"] == 1.0
    assert medidas["regret"] == 0.0


def test_um_erro_constante_ordena_perfeitamente_mesmo_com_mae_alto():
    medidas = medidas_do_conjunto(MEDIDO, MEDIDO + 1000.0, 0.0)
    assert medidas["credito"] == pytest.approx(3.0)
    assert medidas["regret"] == 0.0


def test_previsao_invertida_erra_todos_os_pares_e_escolhe_a_pior():
    medidas = medidas_do_conjunto(MEDIDO, -MEDIDO, 0.0)
    assert medidas["credito"] == 0.0
    assert medidas["top1"] == 0.0
    assert medidas["regret"] == pytest.approx(MEDIDO.max() - MEDIDO.min())


def test_previsao_constante_vale_o_acaso_sem_depender_de_semente():
    medidas = medidas_do_conjunto(MEDIDO, np.full(3, 5.0), 0.0)
    assert medidas["credito"] == pytest.approx(0.5 * medidas["pares"])
    assert medidas["top1"] == pytest.approx(1 / 3)
    assert medidas["regret"] == pytest.approx(medidas["regret_acaso"])
    assert medidas["regret_acaso"] == pytest.approx(MEDIDO.mean() - MEDIDO.min())


def test_pares_empatados_no_medido_e_abaixo_do_corte_nao_contam():
    medido = np.array([1000.0, 1000.0, 1000.0 + DIFERENCA_GRANDE / 2, 5000.0])
    assert medidas_do_conjunto(medido, medido, 0.0)["pares"] == 5
    assert medidas_do_conjunto(medido, medido, DIFERENCA_GRANDE)["pares"] == 3


def test_ic_da_razao_cobre_o_valor_e_o_complemento_inverte_o_sinal():
    rng = np.random.default_rng(0)
    numerador = np.random.default_rng(1).uniform(1, 3, 40)
    denominador = np.full(40, 4.0)
    valor, inferior, superior = ic_razao(numerador, denominador, BOOTSTRAP_PEQUENO, rng)
    assert inferior <= valor <= superior
    complemento, _, _ = ic_razao(numerador, denominador, BOOTSTRAP_PEQUENO, rng, complemento=True)
    assert complemento == pytest.approx(1 - valor)
    media, inferior, superior = ic_media(numerador, BOOTSTRAP_PEQUENO, rng)
    assert inferior <= media <= superior


def previsoes_sinteticas(n_participantes: int = 12) -> pd.DataFrame:
    """Cada `linha` é a mesma refeição em todas as repetições e cenários, como na validação."""
    gerador = np.random.default_rng(0)
    base = []
    for participante in range(n_participantes):
        for tipo in ("cafe", "almoco"):
            for _ in range(3):
                alvo = gerador.uniform(500, 6000)
                base.append(
                    {
                        "linha": len(base),
                        "participante": participante,
                        "tipo": tipo,
                        ALVO: alvo,
                        "rede": alvo,
                        "xgboost": alvo + gerador.normal(0, 1500),
                        "linear": gerador.uniform(500, 6000),
                        "media": 3000.0 + 100 * participante,
                        "desvio": 1.0,
                    }
                )
    base = pd.DataFrame(base)
    copias = [
        base.assign(cenario=cenario, perda="mae", repeticao=repeticao)
        for cenario in ("ii", "i")
        for repeticao in range(2)
    ]
    return pd.concat(copias, ignore_index=True)


def test_conjuntos_tem_ao_menos_dois_e_tiram_a_media_entre_repeticoes():
    previsoes = previsoes_sinteticas(3)
    previsoes.loc[previsoes["repeticao"] == 1, "rede"] += 100.0
    # A pessoa 0 fica com um só café, que não forma conjunto.
    previsoes = previsoes[~previsoes["linha"].isin([1, 2])]
    conjuntos = conjuntos_de_decisao(previsoes[previsoes["cenario"] == "ii"], "rede")
    assert len(conjuntos) == 3 * 2 - 1
    assert all(len(tabela) >= 2 for _, tabela in conjuntos)
    for _, tabela in conjuntos:
        assert (tabela["previsto"] - tabela["medido"]).to_numpy() == pytest.approx(50.0)


def test_analise_poe_o_modelo_perfeito_no_topo_e_a_media_no_acaso():
    medidas, contrastes = analisar(previsoes_sinteticas(), bootstrap=BOOTSTRAP_PEQUENO, semente=0)
    pegar = lambda modelo, medida: medidas[  # noqa: E731
        (medidas["modelo"] == modelo) & (medidas["medida"] == medida) & (medidas["cenario"] == "ii")
    ]["valor"].iloc[0]
    assert pegar("rede", "acerto_de_par") == pytest.approx(1.0)
    assert pegar("rede", "regret_evitado") == pytest.approx(1.0)
    assert pegar("media", "acerto_de_par") == pytest.approx(0.5)
    assert pegar("media", "regret_evitado") == pytest.approx(0.0)
    assert pegar("acaso", "top1") == pytest.approx(1 / 3)
    assert (contrastes.groupby("medida").size() == 7).all()
    assert (contrastes["p_holm"] >= contrastes["p"] - 1e-12).all()
    assert (contrastes["ic_inferior"] <= contrastes["ic_superior"]).all()
