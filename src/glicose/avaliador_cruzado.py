"""Avaliador cruzado dos planos: o XGBoost julga o que a rede escolheu.

O AG minimiza a iAUC de D9 prevista pela rede, e por isso pode explorar os defeitos dela:
um plano que parece bom para a rede e não para outro modelo. Aqui um XGBoost, treinado em
D1 a D6 com os mesmos atributos mas sem ter guiado a busca, reavalia os planos de
`experimentos`. Se o ganho do AG sobre os baselines sobrevive ao outro modelo, ele não é só
um artefato da rede.

Limites: os dois modelos vêm dos mesmos dados de D1 a D6 e dos mesmos atributos, então o
cruzamento é um teste de robustez ao modelo, não uma medida independente da glicose. Só
medir a glicose de quem seguisse o plano responderia isso.

Lê `artefatos/resultados.parquet` (saída de `experimentos`) e grava em
`artefatos/avaliador_cruzado/`.

Autores: Miguel Mochizuki Silva
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from glicose import baselines_modelo, simulador
from glicose.baselines_modelo import Particao
from glicose.esquema import DIAS_HABITO
from glicose.experimentos import ARQUIVO_RESULTADOS, DIA_ALVO
from glicose.refeicoes import ARTEFATOS
from glicose.validacao import holm, ic_mediana, p_wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PASTA = ARTEFATOS / "avaliador_cruzado"
BOOTSTRAP = 10_000
SEMENTE = 0
# A frente do NSGA-II tem dezenas de planos por execução e não entra na comparação.
FORA = ("nsga2_frente",)
REFERENCIAS = ("habito", "real", "aleatoria", "menos_carbo_caminhada")
AVALIADORES = {"rede": "rede", "xgboost": "XGBoost"}
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#666666"


def entradas_dos_planos(resultados: pd.DataFrame, perfis: pd.DataFrame) -> pd.DataFrame:
    """Refeições dos planos no formato do simulador.

    `experimentos` não grava a glicose de base nem os minutos ativos, mas eles se refazem: a
    base é a glicemia de jejum da pessoa (como em `plano.para_refeicoes`), e os minutos
    ativos são a caminhada do plano.
    """
    jejum = perfis.set_index("participante")["glicose_jejum_cgm"]
    return resultados.assign(
        glicose_pre=resultados["participante"].map(jejum),
        minutos_ativos_60=resultados["caminhada"],
    )


def prever_com_xgboost(
    refeicoes: pd.DataFrame, planos: pd.DataFrame, perfis: pd.DataFrame
) -> np.ndarray:
    """iAUC prevista pelo XGBoost de `baselines_modelo`, treinado em D1 a D6.

    A previsão é limitada entre zero e a maior iAUC do treino, como faz o simulador.
    """
    estudo = simulador.particao_do_estudo(refeicoes, perfis)
    habito = estudo.recortar(estudo.refeicoes["dia"].isin(DIAS_HABITO).to_numpy())
    teste = Particao(planos, simulador.montar_atributos(planos, perfis))
    previsto = baselines_modelo.xgboost(habito, teste)
    return np.clip(previsto, simulador.IAUC_MINIMA, habito.iauc.max())


def d9_por_participante(planos: pd.DataFrame) -> pd.DataFrame:
    """iAUC de D9 de cada participante e estratégia, com a média entre sementes.

    Args:
        planos: Refeições dos planos, com `iauc` (rede) e `iauc_xgboost`.

    Returns:
        Tabela com o participante e a estratégia no índice e uma coluna por avaliador.
    """
    d9 = planos[planos["dia"] == DIA_ALVO].fillna({"semente": -1})
    por_plano = d9.groupby(["participante", "estrategia", "semente", "plano"])[
        ["iauc", "iauc_xgboost"]
    ].sum()
    por_plano.columns = list(AVALIADORES)
    return por_plano.groupby(["participante", "estrategia"]).mean()


def contrastes(
    d9: pd.DataFrame,
    bootstrap: int = BOOTSTRAP,
    semente: int = SEMENTE,
    referencias: tuple[str, ...] = REFERENCIAS,
    estrategia: str = "ag",
) -> pd.DataFrame:
    """Diferença pareada por participante da iAUC de D9 entre uma estratégia e cada referência.

    A estratégia é o AG guiado pela rede, salvo se `estrategia` disser outra.

    Negativa quer dizer que a estratégia reduz a iAUC. O Holm corrige dentro de cada avaliador.

    Returns:
        Uma linha por avaliador e referência, com a mediana, o intervalo e os valores p.
    """
    rng = np.random.default_rng(semente)
    comparada = d9.xs(estrategia, level="estrategia")
    linhas = []
    for avaliador in AVALIADORES:
        familia = []
        for referencia in referencias:
            base = d9.xs(referencia, level="estrategia")[avaliador]
            diferenca = (comparada[avaliador] - base).dropna().to_numpy()
            mediana, inferior, superior = ic_mediana(diferenca, bootstrap, rng)
            familia.append(
                {
                    "avaliador": avaliador,
                    "referencia": referencia,
                    "participantes": len(diferenca),
                    "diferenca": mediana,
                    "ic_inferior": inferior,
                    "ic_superior": superior,
                    "menores": float((diferenca < 0).mean()),
                    "p": p_wilcoxon(diferenca),
                }
            )
        tabela = pd.DataFrame(familia)
        tabela["p_holm"] = holm(tabela["p"].to_numpy())
        linhas.append(tabela)
    return pd.concat(linhas, ignore_index=True)


def otimismo(d9: pd.DataFrame) -> pd.Series:
    """Quanto a rede acha o plano melhor que o XGBoost, mediana por estratégia.

    É `iAUC da rede - iAUC do XGBoost`: valores mais negativos, mais otimismo da rede. Se o AG
    explora os defeitos da rede, o otimismo dele passa o das estratégias que não a otimizam.
    """
    return (d9["rede"] - d9["xgboost"]).groupby("estrategia").median()


def medianas(d9: pd.DataFrame) -> pd.DataFrame:
    """Mediana entre participantes da iAUC de D9 de cada estratégia, por avaliador."""
    return d9.groupby("estrategia").median()


def desenhar(d9: pd.DataFrame, pasta: Path = PASTA, arquivo: str = "avaliador_cruzado.png") -> None:
    """iAUC de D9 por estratégia e avaliador (mediana entre participantes)."""
    tabela = medianas(d9)
    ordem = tabela["rede"].sort_values().index
    figura, eixo = plt.subplots(figsize=(8, 4))
    posicao = np.arange(len(ordem))
    for deslocamento, avaliador, cor in ((-0.2, "rede", AZUL), (0.2, "xgboost", LARANJA)):
        eixo.barh(
            posicao + deslocamento,
            tabela.loc[ordem, avaliador],
            0.38,
            color=cor,
            label=AVALIADORES[avaliador],
        )
    eixo.set_yticks(posicao, ordem)
    eixo.invert_yaxis()
    eixo.set_xlabel("iAUC de D9 (mg/dL·min), mediana entre participantes", color=CINZA)
    eixo.legend(frameon=False)
    for lado in ("top", "right"):
        eixo.spines[lado].set_visible(False)
    figura.tight_layout()
    figura.savefig(pasta / arquivo, dpi=150)
    plt.close(figura)


def imprimir(d9: pd.DataFrame, comparacoes: pd.DataFrame) -> None:
    """Escreve o relatório no terminal."""
    print("== iAUC de D9, mediana entre participantes ==")
    print(medianas(d9).round(0).to_string(), "\n")
    print("== otimismo da rede (rede - XGBoost, mediana) ==")
    print(otimismo(d9).round(0).to_string(), "\n")
    print("== AG contra cada referência (negativo = AG reduz a iAUC) ==")
    print(comparacoes.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = parser.parse_args()

    refeicoes = pd.read_parquet(ARTEFATOS / "refeicoes.parquet")
    perfis = pd.read_parquet(ARTEFATOS / "perfis.parquet")
    resultados = pd.read_parquet(ARQUIVO_RESULTADOS)
    planos = entradas_dos_planos(resultados[~resultados["estrategia"].isin(FORA)], perfis)
    planos = planos.assign(iauc_xgboost=prever_com_xgboost(refeicoes, planos, perfis))

    d9 = d9_por_participante(planos)
    comparacoes = contrastes(d9, args.bootstrap)
    PASTA.mkdir(parents=True, exist_ok=True)
    d9.to_parquet(PASTA / "d9.parquet")
    comparacoes.to_parquet(PASTA / "contrastes.parquet")
    desenhar(d9)
    imprimir(d9, comparacoes)


if __name__ == "__main__":
    main()
