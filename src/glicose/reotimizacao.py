"""Reotimiza o AG com o XGBoost no lugar da rede.

O avaliador cruzado mostrou que o AG empata com a heurística de menos carbo e caminhada
máxima. Aqui a pergunta muda de juiz: se o XGBoost guiar a busca, o AG passa a heurística
quando o XGBoost avalia? E o plano que o XGBoost escolhe continua bom para a rede, que não
o guiou? Para cada participante e semente roda o AG e a busca aleatória (com o mesmo número
de avaliações) guiados pelo XGBoost, e mede a iAUC de D9 de cada plano nos dois modelos.

Limite: os dois modelos vêm dos mesmos dados de D1 a D6, como em `avaliador_cruzado`.

Lê as tabelas de `artefatos/`, como `experimentos`, e grava em `artefatos/reotimizacao/`.

Autores: Miguel Mochizuki Silva
"""

import argparse
import os
import time
from dataclasses import dataclass
from functools import cache

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from glicose import ag, avaliador_cruzado, baselines_modelo, experimentos, otimizadores, simulador
from glicose.ag import ConfigAG
from glicose.esquema import DIAS_HABITO
from glicose.recomendar import CONFIG, d7_d8_do_habito, medir
from glicose.refeicoes import ARTEFATOS

PASTA = ARTEFATOS / "reotimizacao"
ARQUIVO = PASTA / "planos.parquet"
SEMENTES = 10
THREADS_DO_XGBOOST = 1
ESTRATEGIAS = ("ag_xgboost", "aleatoria_xgboost")
# O AG guiado pelo XGBoost contra o que o avaliador cruzado já mediu e contra a busca aleatória
# guiada por ele. A heurística é a pergunta central.
MOSTRADAS = ("ag", *ESTRATEGIAS, "menos_carbo_caminhada", "aleatoria", "habito")
REFERENCIAS = ("menos_carbo_caminhada", "ag", "aleatoria_xgboost", "habito")


@dataclass(frozen=True)
class SimuladorXGBoost:
    """XGBoost treinado em D1 a D6, com a interface de `simulador.Simulador.prever`.

    Attributes:
        modelo: XGBoost treinado, com uma thread para rodar dentro de um processo do pool.
        iauc_maxima: Maior iAUC do treino, o teto da previsão, como na rede.
    """

    modelo: XGBRegressor
    iauc_maxima: float

    def prever(self, perfil: pd.Series, refeicoes: pd.DataFrame) -> np.ndarray:
        """Prevê a iAUC de refeições de uma pessoa, limitada entre zero e o teto do treino."""
        atributos = simulador.montar_atributos(refeicoes, pd.DataFrame([perfil]))
        previsto = self.modelo.predict(atributos)
        return np.clip(previsto, simulador.IAUC_MINIMA, self.iauc_maxima)


def treinar_xgboost(refeicoes: pd.DataFrame, perfis: pd.DataFrame) -> SimuladorXGBoost:
    """Treina o XGBoost do estudo em D1 a D6 de todos os participantes."""
    estudo = simulador.particao_do_estudo(refeicoes, perfis)
    habito = estudo.recortar(estudo.refeicoes["dia"].isin(DIAS_HABITO).to_numpy())
    modelo = baselines_modelo.construir_xgboost().fit(habito.atributos, habito.iauc)
    modelo.set_params(n_jobs=THREADS_DO_XGBOOST)
    return SimuladorXGBoost(modelo, float(habito.iauc.max()))


@cache
def dados() -> dict:
    """Tabelas, rede e XGBoost, carregados uma vez por processo."""
    tabelas = experimentos.dados()
    tabelas["xgboost"] = treinar_xgboost(tabelas["refeicoes"], tabelas["perfis"])
    return tabelas


def linha(planos, nome, semente, perfil, cardapio, simuladores, config, avaliacoes, segundos):
    """Métricas de um plano nos dois simuladores.

    Args:
        planos: Planos a medir (um só aqui).
        nome: Nome da estratégia.
        semente: Semente da execução.
        perfil: Linha da tabela `perfis`.
        cardapio: Tabela `cardapio`.
        simuladores: Funções `{"rede": ..., "xgboost": ...}` que preveem a iAUC.
        config: Hiperparâmetros do AG, para os pesos da aptidão.
        avaliacoes: Avaliações gastas na busca.
        segundos: Tempo da busca.
    """
    planos = d7_d8_do_habito(planos, perfil, cardapio)
    medidas = {
        avaliador: medir(planos, simular, perfil, cardapio, config.lambdas).iloc[0]
        for avaliador, simular in simuladores.items()
    }
    return {
        "participante": perfil["participante"],
        "grupo": perfil["grupo"],
        "estrategia": nome,
        "semente": semente,
        "d9_rede": medidas["rede"]["iauc_d9"],
        "d9_xgboost": medidas["xgboost"]["iauc_d9"],
        "distancia_habito": medidas["xgboost"]["distancia_habito"],
        "dias_fora_kcal": medidas["xgboost"]["dias_fora_kcal"],
        "dias_fora_proteina": medidas["xgboost"]["dias_fora_proteina"],
        "avaliacoes": avaliacoes,
        "segundos": segundos,
    }


def rodar_tarefa(participante: int, semente: int, config: ConfigAG = CONFIG) -> pd.DataFrame:
    """AG e busca aleatória guiados pelo XGBoost para um participante e uma semente."""
    tabelas = dados()
    perfil = tabelas["perfis"].loc[participante]
    cardapio = tabelas["cardapio"]
    simuladores = {
        "rede": lambda refeicoes: tabelas["simulador"].prever(perfil, refeicoes),
        "xgboost": lambda refeicoes: tabelas["xgboost"].prever(perfil, refeicoes),
    }
    guia = simuladores["xgboost"]

    inicio = time.perf_counter()
    resultado = ag.rodar(config, guia, perfil, cardapio, semente)
    segundos_ag = time.perf_counter() - inicio

    inicio = time.perf_counter()
    aleatoria = otimizadores.busca_aleatoria(
        resultado.avaliacoes, guia, perfil, cardapio, config.lambdas, semente, config.horario_livre
    )
    segundos_aleatoria = time.perf_counter() - inicio

    buscas = (
        (ESTRATEGIAS[0], resultado, segundos_ag),
        (ESTRATEGIAS[1], aleatoria, segundos_aleatoria),
    )
    return pd.DataFrame(
        [
            linha(r.melhor, nome, semente, perfil, cardapio, simuladores, config, r.avaliacoes, seg)
            for nome, r, seg in buscas
        ]
    )


def d9_por_participante(planos: pd.DataFrame) -> pd.DataFrame:
    """iAUC de D9 por participante e estratégia, com a média entre sementes.

    Returns:
        Tabela como a de `avaliador_cruzado.d9_por_participante`, com as colunas `rede` e
        `xgboost`.
    """
    medias = planos.groupby(["participante", "estrategia"])[["d9_rede", "d9_xgboost"]].mean()
    medias.columns = list(avaliador_cruzado.AVALIADORES)
    return medias


def comparar(
    planos: pd.DataFrame,
    d9_cruzado: pd.DataFrame,
    bootstrap: int = avaliador_cruzado.BOOTSTRAP,
    semente: int = avaliador_cruzado.SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """iAUC de D9 e contrastes do AG guiado pelo XGBoost contra as referências.

    Args:
        planos: Saída de `rodar_tarefa`, uma linha por participante, semente e estratégia.
        d9_cruzado: `avaliador_cruzado.d9_por_participante` dos planos guiados pela rede.
        bootstrap: Número de reamostragens.
        semente: Semente do bootstrap.

    Returns:
        Tupla `(d9, contrastes)`, com a iAUC de D9 por participante e estratégia.
    """
    d9 = pd.concat([d9_cruzado, d9_por_participante(planos)]).sort_index()
    comparacoes = avaliador_cruzado.contrastes(
        d9, bootstrap, semente, REFERENCIAS, estrategia=ESTRATEGIAS[0]
    )
    return d9, comparacoes


def analisar(planos: pd.DataFrame, bootstrap: int) -> None:
    """Compara com o avaliador cruzado, grava as tabelas e escreve o relatório."""
    d9_cruzado = pd.read_parquet(avaliador_cruzado.PASTA / "d9.parquet")
    d9, comparacoes = comparar(planos, d9_cruzado, bootstrap)
    medianas = avaliador_cruzado.medianas(d9)
    d9.to_parquet(PASTA / "d9.parquet")
    comparacoes.to_parquet(PASTA / "contrastes.parquet")
    mostradas = d9.index.get_level_values("estrategia").isin(MOSTRADAS)
    avaliador_cruzado.desenhar(d9[mostradas], PASTA, "reotimizacao.png")
    print("== iAUC de D9, mediana entre participantes ==")
    print(medianas.round(0).to_string(), "\n")
    print("== AG guiado pelo XGBoost contra cada referência (negativo = reduz a iAUC) ==")
    print(comparacoes.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sementes", type=int, default=SEMENTES)
    parser.add_argument("--processos", type=int, default=os.cpu_count())
    parser.add_argument("--participantes", type=int, nargs="*")
    parser.add_argument("--so-analisar", action="store_true", help="usa o arquivo já gravado")
    parser.add_argument("--bootstrap", type=int, default=avaliador_cruzado.BOOTSTRAP)
    args = parser.parse_args()
    if args.so_analisar:
        analisar(pd.read_parquet(ARQUIVO), args.bootstrap)
        return

    perfis = pd.read_parquet(ARTEFATOS / "perfis.parquet")
    grupos = experimentos.elegiveis(pd.read_parquet(ARTEFATOS / "dias.parquet"), perfis)
    if args.participantes:
        grupos = grupos.loc[args.participantes]
    tarefas = [(p, s) for p in grupos.index for s in range(args.sementes)]

    # Como em `experimentos`: com python -m este arquivo é o __main__, e os processos filhos
    # não acham as funções dele. Importado pelo nome do pacote, a tarefa chega como referência.
    from glicose.reotimizacao import rodar_tarefa as tarefa

    inicio = time.perf_counter()
    saidas = joblib.Parallel(n_jobs=args.processos)(joblib.delayed(tarefa)(*t) for t in tarefas)
    PASTA.mkdir(parents=True, exist_ok=True)
    planos = pd.concat(saidas, ignore_index=True)
    planos.to_parquet(ARQUIVO, index=False)
    print(
        f"{len(grupos)} participantes, {len(tarefas)} tarefas, {time.perf_counter() - inicio:.0f} s"
    )
    print(f"gravado em {ARQUIVO} ({len(planos)} linhas)")
    analisar(planos, args.bootstrap)


if __name__ == "__main__":
    main()
