"""Qualidade da decisão do simulador: acerto de par, acerto do melhor e regret.

O recomendador escolhe, entre refeições da mesma pessoa, a que tem a menor iAUC prevista.
O MAE mede o erro de cada previsão, mas não diz se a escolha é boa: um modelo que erra
sempre o mesmo valor ordena as refeições perfeitamente. Este módulo mede a decisão.

Um conjunto de decisão reúne as refeições de uma pessoa, do mesmo tipo, em D7 a D9 (cerca
de 3). Em cada conjunto, o modelo escolhe a refeição de menor previsão, e a melhor é a de
menor iAUC medida. As medidas, com a referência de cada uma:

- Acerto de par: fração de pares do conjunto em que o modelo ordena como a iAUC medida.
  É a concordância de Harrell (1982), com empate na previsão valendo meio acerto, e se
  relaciona com o tau de Kendall por `tau = 2 * acerto - 1` quando não há empates.
- Acerto do melhor (top-1): fração de conjuntos em que a escolha é a melhor refeição, contra
  o acaso de `1 / tamanho do conjunto`.
- Regret: iAUC da refeição escolhida menos a menor iAUC do conjunto, como no regret de
  decisão de Elmachtoub e Grigas (2022). O regret evitado compara com a escolha ao acaso:
  `1 - regret / regret_ao_acaso`.

Os empates na previsão se resolvem em média, como se o desempate fosse sorteado, então o
resultado não depende de semente. A unidade estatística é o participante, com bootstrap
sobre participantes e Wilcoxon pareado com Holm, como em `validacao`.

Autores: Miguel Mochizuki Silva
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from glicose import validacao
from glicose.baselines_modelo import ALVO, BASELINES
from glicose.validacao import PERDA_PRINCIPAL, holm, p_wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PASTA = validacao.PASTA.parent / "decisao"
BOOTSTRAP = 10_000
SEMENTE = 0
MODELOS = ("rede", *BASELINES)
CENARIOS = ("ii", "i")
# Corte do acerto de par entre refeições bem diferentes. É arbitrário, e fica como
# sensibilidade: a diferença média entre duas repetições do mesmo shake é de ~1800.
DIFERENCA_GRANDE = 1000
MINIMO_DO_CONJUNTO = 2
AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#666666"
SIGNIFICATIVO = 0.05


def medidas_do_conjunto(medido: np.ndarray, previsto: np.ndarray, corte: float) -> dict:
    """Acerto de par, acerto do melhor e regret de um conjunto de decisão.

    Args:
        medido: iAUC medida de cada refeição do conjunto.
        previsto: iAUC prevista, na mesma ordem.
        corte: Só contam os pares com diferença medida acima de `corte`.

    Returns:
        Crédito e número de pares, acerto do melhor (esperado sob desempate sorteado e o do
        acaso) e regret (esperado e o da escolha ao acaso).
    """
    credito, pares = 0.0, 0
    for i in range(len(medido)):
        for j in range(i + 1, len(medido)):
            if abs(medido[i] - medido[j]) <= corte:
                continue
            pares += 1
            if previsto[i] == previsto[j]:
                credito += 0.5
            else:
                credito += float((previsto[i] < previsto[j]) == (medido[i] < medido[j]))
    escolhidas = previsto == previsto.min()
    melhores = medido == medido.min()
    return {
        "credito": credito,
        "pares": pares,
        "top1": float(melhores[escolhidas].mean()),
        "top1_acaso": float(melhores.mean()),
        "regret": float(medido[escolhidas].mean() - medido.min()),
        "regret_acaso": float(medido.mean() - medido.min()),
    }


def conjuntos_de_decisao(previsoes: pd.DataFrame, modelo: str) -> list[tuple[int, pd.DataFrame]]:
    """Conjuntos de decisão de um modelo, com a previsão média entre repetições.

    Returns:
        Lista de `(participante, tabela)`, com as colunas `medido` e `previsto`.
    """
    refeicoes = previsoes.groupby("linha").agg(
        participante=("participante", "first"),
        tipo=("tipo", "first"),
        medido=(ALVO, "first"),
        previsto=(modelo, "mean"),
    )
    grupos = refeicoes.groupby(["participante", "tipo"])
    return [(p, g) for (p, _), g in grupos if len(g) >= MINIMO_DO_CONJUNTO]


def por_participante(previsoes: pd.DataFrame, modelo: str) -> pd.DataFrame:
    """Somas das medidas de decisão de cada participante, com o número de conjuntos.

    Returns:
        Tabela indexada por participante, com `credito_0`, `pares_0`, `credito_grande`,
        `pares_grande`, `top1`, `top1_acaso`, `regret`, `regret_acaso` e `conjuntos`.
    """
    linhas = []
    for participante, conjunto in conjuntos_de_decisao(previsoes, modelo):
        medido, previsto = conjunto["medido"].to_numpy(), conjunto["previsto"].to_numpy()
        todos = medidas_do_conjunto(medido, previsto, 0.0)
        grandes = medidas_do_conjunto(medido, previsto, DIFERENCA_GRANDE)
        linhas.append(
            {
                "participante": participante,
                "credito_0": todos["credito"],
                "pares_0": todos["pares"],
                "credito_grande": grandes["credito"],
                "pares_grande": grandes["pares"],
                "top1": todos["top1"],
                "top1_acaso": todos["top1_acaso"],
                "regret": todos["regret"],
                "regret_acaso": todos["regret_acaso"],
                "conjuntos": 1,
            }
        )
    return pd.DataFrame(linhas).groupby("participante").sum()


def ic_razao(
    numerador: np.ndarray,
    denominador: np.ndarray,
    bootstrap: int,
    rng: np.random.Generator,
    complemento: bool = False,
) -> tuple[float, float, float]:
    """Razão das somas entre participantes, com intervalo de 95% por bootstrap sobre eles.

    Args:
        numerador: Um valor por participante.
        denominador: Um valor por participante.
        bootstrap: Número de reamostragens.
        rng: Gerador aleatório.
        complemento: Se verdadeiro, devolve `1 - razão`, como o regret evitado.

    Returns:
        Tupla `(valor, limite_inferior, limite_superior)`.
    """
    sorteio = rng.integers(0, len(numerador), (bootstrap, len(numerador)))
    razoes = numerador[sorteio].sum(axis=1) / denominador[sorteio].sum(axis=1)
    pontual = numerador.sum() / denominador.sum()
    if complemento:
        razoes, pontual = 1 - razoes, 1 - pontual
    inferior, superior = np.percentile(razoes, [2.5, 97.5])
    return float(pontual), float(inferior), float(superior)


def ic_media(
    valores: np.ndarray, bootstrap: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Média e intervalo de 95% por bootstrap sobre participantes.

    A mediana não serve aqui: muitos participantes escolhem igual nos dois modelos, e a
    diferença deles é zero.
    """
    sorteio = rng.integers(0, len(valores), (bootstrap, len(valores)))
    inferior, superior = np.percentile(valores[sorteio].mean(axis=1), [2.5, 97.5])
    return float(valores.mean()), float(inferior), float(superior)


def resumo(tabela: pd.DataFrame, bootstrap: int, rng: np.random.Generator) -> list[dict]:
    """Medidas de decisão de um modelo, com intervalo por bootstrap sobre participantes."""
    t = {coluna: tabela[coluna].to_numpy(dtype=float) for coluna in tabela}
    medidas = {
        "acerto_de_par": (t["credito_0"], t["pares_0"], False),
        "acerto_de_par_diferenca_grande": (t["credito_grande"], t["pares_grande"], False),
        "top1": (t["top1"], t["conjuntos"], False),
        "regret": (t["regret"], t["conjuntos"], False),
        "regret_evitado": (t["regret"], t["regret_acaso"], True),
    }
    linhas = []
    for nome, (numerador, denominador, complemento) in medidas.items():
        valor, inferior, superior = ic_razao(numerador, denominador, bootstrap, rng, complemento)
        linhas.append(
            {"medida": nome, "valor": valor, "ic_inferior": inferior, "ic_superior": superior}
        )
    return linhas


def acaso(tabela: pd.DataFrame) -> list[dict]:
    """Valores esperados da escolha ao acaso, com os mesmos conjuntos."""
    conjuntos = tabela["conjuntos"].sum()
    valores = {
        "acerto_de_par": 0.5,
        "acerto_de_par_diferenca_grande": 0.5,
        "top1": tabela["top1_acaso"].sum() / conjuntos,
        "regret": tabela["regret_acaso"].sum() / conjuntos,
        "regret_evitado": 0.0,
    }
    return [{"medida": nome, "valor": valor} for nome, valor in valores.items()]


def contrastes(
    tabelas: dict[tuple[str, str], pd.DataFrame], bootstrap: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Contrastes pareados por participante do regret e do acerto de par.

    A diferença é da rede menos o outro modelo no regret (negativa quer dizer que a rede
    escolhe melhor) e no acerto de par (positiva quer dizer que a rede ordena melhor). O
    Holm corrige dentro de cada medida.

    Returns:
        Uma linha por contraste e medida, com a média das diferenças, o intervalo e os valores p.
    """
    pares = [(cenario, "rede", baseline) for cenario in CENARIOS for baseline in BASELINES]
    linhas = []
    for medida, calcula in (
        ("regret", lambda t: t["regret"] / t["conjuntos"]),
        ("acerto_de_par", lambda t: t["credito_0"] / t["pares_0"].where(t["pares_0"] > 0)),
    ):
        familia = []
        comparacoes = [(f"{c}: {a} contra {b}", tabelas[c, a], tabelas[c, b]) for c, a, b in pares]
        comparacoes.append(
            ("rede, pessoa conhecida contra nova", tabelas["i", "rede"], tabelas["ii", "rede"])
        )
        for nome, a, b in comparacoes:
            diferenca = (calcula(a) - calcula(b)).dropna().to_numpy()
            media, inferior, superior = ic_media(diferenca, bootstrap, rng)
            familia.append(
                {
                    "medida": medida,
                    "contraste": nome,
                    "diferenca": media,
                    "ic_inferior": inferior,
                    "ic_superior": superior,
                    "p": p_wilcoxon(diferenca),
                }
            )
        tabela = pd.DataFrame(familia)
        tabela["p_holm"] = holm(tabela["p"].to_numpy())
        linhas.append(tabela)
    return pd.concat(linhas, ignore_index=True)


def analisar(
    previsoes: pd.DataFrame, bootstrap: int = BOOTSTRAP, semente: int = SEMENTE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Medidas de decisão de cada modelo e cenário, e os contrastes entre eles.

    Args:
        previsoes: Saída de `validacao`, com a perda principal.
        bootstrap: Número de reamostragens.
        semente: Semente do bootstrap.

    Returns:
        Tupla `(medidas, contrastes)`.
    """
    rng = np.random.default_rng(semente)
    previsoes = previsoes[previsoes["perda"] == PERDA_PRINCIPAL]
    tabelas, linhas = {}, []
    for cenario in CENARIOS:
        do_cenario = previsoes[previsoes["cenario"] == cenario]
        for modelo in MODELOS:
            tabela = por_participante(do_cenario, modelo)
            tabelas[cenario, modelo] = tabela
            linhas += [
                {"cenario": cenario, "modelo": modelo, **linha}
                for linha in resumo(tabela, bootstrap, rng)
            ]
        linhas += [
            {"cenario": cenario, "modelo": "acaso", **linha}
            for linha in acaso(tabelas[cenario, "rede"])
        ]
    return pd.DataFrame(linhas), contrastes(tabelas, bootstrap, rng)


def desenhar(medidas: pd.DataFrame, pasta: Path = PASTA) -> None:
    """Acerto de par, acerto do melhor e regret evitado, por modelo e cenário."""
    figura, eixos = plt.subplots(1, 3, figsize=(11, 3.8))
    painel = (
        ("acerto_de_par", "Acerto de par"),
        ("top1", "Acerto do melhor"),
        ("regret_evitado", "Regret evitado"),
    )
    modelos = [m for m in MODELOS]
    for ax, (medida, titulo) in zip(eixos, painel, strict=True):
        for deslocamento, cenario, cor in ((-0.12, "ii", AZUL), (0.12, "i", LARANJA)):
            for i, modelo in enumerate(modelos):
                linha = medidas[
                    (medidas["medida"] == medida)
                    & (medidas["modelo"] == modelo)
                    & (medidas["cenario"] == cenario)
                ].iloc[0]
                ax.plot(
                    [linha["ic_inferior"], linha["ic_superior"]],
                    [i + deslocamento] * 2,
                    color=cor,
                    linewidth=2,
                )
                ax.plot(linha["valor"], i + deslocamento, "o", color=cor, markersize=6)
        referencia = medidas[(medidas["medida"] == medida) & (medidas["modelo"] == "acaso")][
            "valor"
        ].iloc[0]
        ax.axvline(referencia, color=CINZA, linestyle="--", linewidth=1.2)
        ax.set_yticks(range(len(modelos)), modelos)
        ax.invert_yaxis()
        ax.set_title(titulo, loc="left", fontsize=11)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
    eixos[1].set_yticklabels([])
    eixos[2].set_yticklabels([])
    figura.text(
        0.01,
        0.01,
        "azul: pessoa nova · laranja: pessoa conhecida · tracejado: acaso",
        fontsize=9,
        color=CINZA,
    )
    figura.tight_layout(rect=(0, 0.04, 1, 1))
    figura.savefig(pasta / "decisao.png", dpi=150)
    plt.close(figura)


def imprimir(medidas: pd.DataFrame, contrastes: pd.DataFrame) -> None:
    """Escreve o relatório no terminal."""
    for cenario in CENARIOS:
        print(f"== cenário {cenario} ==")
        tabela = medidas[medidas["cenario"] == cenario].pivot(
            index="modelo", columns="medida", values="valor"
        )
        print(tabela.round(2).to_string(), "\n")
    print("== contrastes (por participante) ==")
    print(contrastes.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    args = parser.parse_args()

    medidas, comparacoes = analisar(validacao.ler_previsoes(), args.bootstrap, args.semente)
    PASTA.mkdir(parents=True, exist_ok=True)
    medidas.to_parquet(PASTA / "medidas.parquet")
    comparacoes.to_parquet(PASTA / "contrastes.parquet")
    desenhar(medidas)
    imprimir(medidas, comparacoes)


if __name__ == "__main__":
    main()
