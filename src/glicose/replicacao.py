"""Réplica da validação técnica do artigo do CGMacros e teste do restante da base.

O artigo prevê a AUC e a iAUC de 2 horas do café da manhã (os mesmos 10 shakes para todos),
com XGBoost, deixando um participante de fora por vez. Este módulo refaz essa conta, que
serve de baseline dos autores, e mede o que muda quando o modelo recebe também o segundo
sensor, o histórico de glicose, a frequência cardíaca, o horário e o microbioma.

Tudo o que entra além do artigo existe antes da refeição. A glicose usa só as leituras reais
do sensor até o instante da refeição, porque a interpolação minuto a minuto mistura leituras
futuras nos minutos anteriores.

Autores: Miguel Mochizuki Silva
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import LeaveOneGroupOut
from xgboost import XGBRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from glicose import leitura, refeicoes
from glicose.esquema import MACROS, pasta_dados
from glicose.validacao import holm, ic_mediana, p_wilcoxon

PASTA = refeicoes.ARTEFATOS / "replicacao"
BOOTSTRAP = 10_000
SEMENTE = 0
ALVOS = ("auc", "iauc")

# Fig. 4 do artigo: correlação entre o previsto e o medido na AUC e na iAUC de 2 horas.
ARTIGO = {"auc": 0.89, "iauc": 0.64}
# Hiperparâmetros do artigo, sem L2.
XGBOOST_ARTIGO = {
    "n_estimators": 80,
    "max_depth": 1,
    "learning_rate": 0.2,
    "reg_alpha": 1,
    "reg_lambda": 0,
}

COLUNAS_BIO = {
    "subject": "participante",
    "BMI": "imc",
    "Age": "idade",
    "Gender": "sexo",
    "A1c PDL (Lab)": "hba1c",
    "Fasting GLU - PDL (Lab)": "jejum",
    "Cholesterol": "colesterol",
    "Insulin": "insulina",
    "Triglycerides": "triglicerideos",
    "HDL": "hdl",
    "Non HDL": "nao_hdl",
    "LDL (Cal)": "ldl",
    "VLDL (Cal)": "vldl",
    "Cho/HDL Ratio": "razao_colesterol_hdl",
}
EXAMES = [coluna for coluna in COLUNAS_BIO.values() if coluna != "participante"] + ["homa_ir"]
# O artigo usa os macros, a glicose de base e os exames.
ATRIBUTOS_ARTIGO = ["base", *MACROS, *EXAMES]

# Constante do HOMA-IR com a glicose em mg/dL.
HOMA_DENOMINADOR = 405
JANELA_HISTORICO = pd.Timedelta(hours=24)
MINIMO_LEITURAS_HISTORICO = 24
# A média móvel de 20 min dos METs espia até 10 min à frente, então a janela termina antes.
FOLGA_DA_ATIVIDADE = pd.Timedelta(minutes=10)
JANELA_ATIVIDADE = pd.Timedelta(hours=1)
TENDENCIA = pd.Timedelta(minutes=30)
TAXAS_MAIS_COMUNS = 20
PAR = 2
# Paleta validada (azul, laranja, água) e cinza para o teto.
AZUL, LARANJA, AGUA, CINZA = "#257de0", "#f47230", "#00b894", "#666666"
SIGNIFICATIVO = 0.05
MINIMO_ANTERIORES = 2


def homa_ir(insulina: pd.Series, glicose_de_jejum: pd.Series) -> pd.Series:
    """Resistência à insulina pelo modelo HOMA, com a glicose em mg/dL."""
    return insulina * glicose_de_jejum / HOMA_DENOMINADOR


def ultima_leitura_antes(nativas: pd.Series, instante: pd.Timestamp) -> float:
    """Última leitura real até `instante`, ou NaN se não houver."""
    antes = nativas[:instante]
    return float(antes.iloc[-1]) if len(antes) else np.nan


def contexto(tabela: pd.DataFrame, nativas: dict[str, pd.Series], inicio: pd.Timestamp) -> dict:
    """Informação disponível antes da refeição, além do que o artigo usa.

    Args:
        tabela: CSV do participante em grade de 1 minuto.
        nativas: Leituras reais do Libre e do Dexcom, com as chaves `libre` e `dexcom`.
        inicio: Instante da refeição.

    Returns:
        Segundo sensor, histórico de 24 h do Libre, frequência cardíaca, METs e horário.
        Os valores ausentes ficam NaN.
    """
    libre = nativas["libre"]
    historico = libre[inicio - JANELA_HISTORICO : inicio]
    tem_historico = len(historico) >= MINIMO_LEITURAS_HISTORICO
    final = inicio - FOLGA_DA_ATIVIDADE
    hora = tabela.loc[final - JANELA_ATIVIDADE : final]
    dia = tabela.loc[inicio - JANELA_HISTORICO : final]
    antes_da_tendencia = ultima_leitura_antes(libre, inicio - TENDENCIA)
    return {
        "dexcom_base": ultima_leitura_antes(nativas["dexcom"], inicio),
        "hist_media": historico.mean() if tem_historico else np.nan,
        "hist_dp": historico.std() if tem_historico else np.nan,
        "hist_min": historico.min() if tem_historico else np.nan,
        "tendencia_30min": ultima_leitura_antes(libre, inicio) - antes_da_tendencia,
        "fc_hora": hora["fc"].mean(),
        "fc_24h": dia["fc"].mean(),
        "mets_hora": hora["mets"].mean(),
        "horario": inicio.hour + inicio.minute / 60,
    }


def cafes_do_participante(participante: int, tabela: pd.DataFrame) -> pd.DataFrame:
    """Cafés da manhã de um participante, com a resposta de 2 horas do Libre.

    A AUC é a área total sob a curva da janela, e a iAUC é a área acima da glicose de base.
    Janelas sem cobertura do sensor ficam de fora, como em `refeicoes`.

    Returns:
        Uma linha por café, com `base`, `iauc`, `auc`, os macros e o `contexto`.
    """
    nativas = {sensor: leitura.leituras_nativas(tabela[sensor]) for sensor in ("libre", "dexcom")}
    tipo = leitura.TIPOS_REFEICAO["breakfast"]
    linhas = []
    for inicio, registro in tabela[tabela["refeicao"] == tipo].iterrows():
        resposta = refeicoes.resposta(nativas["libre"], tabela["libre"], inicio)
        if resposta is None:
            continue
        antes = nativas["libre"][:inicio].index[-1]
        depois = nativas["libre"][inicio + refeicoes.JANELA :].index[0]
        minutos, glicose = refeicoes.curva_de_2_horas(
            nativas["libre"][antes:depois], inicio, resposta["base"]
        )
        linhas.append(
            {
                "participante": participante,
                "inicio": inicio,
                "base": resposta["base"],
                "iauc": resposta["iauc"],
                "auc": float(np.trapezoid(glicose, minutos)),
                **registro[list(MACROS)].to_dict(),
                **contexto(tabela, nativas, inicio),
            }
        )
    return pd.DataFrame(linhas)


def ler_cafes() -> pd.DataFrame:
    """Cafés da manhã de todos os participantes."""
    cafes = [
        cafes_do_participante(participante, leitura.ler_participante(participante))
        for participante in leitura.participantes()
    ]
    return pd.concat(cafes, ignore_index=True)


def ler_bio() -> pd.DataFrame:
    """Exames, medidas do corpo e HOMA-IR de cada participante, como no artigo."""
    bio = pd.read_csv(pasta_dados() / "CGMacros" / "bio.csv")
    bio.columns = bio.columns.str.strip()
    bio = bio.rename(columns=COLUNAS_BIO)[list(COLUNAS_BIO.values())]
    bio["sexo"] = (bio["sexo"] == "M").astype(int)
    bio["homa_ir"] = homa_ir(bio["insulina"], bio["jejum"])
    return bio


def ler_microbioma() -> pd.DataFrame:
    """Microbioma de cada participante: riqueza, escores intestinais e as taxas mais comuns.

    As taxas mais comuns são as presentes em mais participantes. A escolha não olha a
    glicose, então não vaza o alvo.
    """
    pasta = pasta_dados() / "CGMacros"
    saude = pd.read_csv(pasta / "gut_health_test.csv").rename(columns={"subject": "participante"})
    escores = [coluna for coluna in saude.columns if coluna != "participante"]
    saude = saude.rename(columns={nome: f"intestino_{i:02d}" for i, nome in enumerate(escores)})
    microbioma = pd.read_csv(pasta / "microbes.csv").rename(columns={"subject": "participante"})
    presenca = microbioma.drop(columns="participante")
    comuns = presenca.sum().nlargest(TAXAS_MAIS_COMUNS).index
    taxas = presenca[comuns].set_axis([f"taxa_{i:02d}" for i in range(len(comuns))], axis=1)
    riqueza = pd.DataFrame(
        {"participante": microbioma["participante"], "riqueza": presenca.sum(axis=1)}
    )
    return saude.merge(pd.concat([riqueza, taxas], axis=1), on="participante", how="outer")


def grupos_extras(tabela: pd.DataFrame) -> dict[str, list[str]]:
    """Colunas de cada tipo de informação que o artigo não usa."""
    return {
        "segundo sensor": ["dexcom_base"],
        "histórico de glicose": ["hist_media", "hist_dp", "hist_min", "tendencia_30min"],
        "frequência cardíaca e atividade": ["fc_hora", "fc_24h", "mets_hora"],
        "horário": ["horario"],
        "saúde intestinal": [c for c in tabela.columns if c.startswith("intestino_")],
        "microbioma": ["riqueza", *[c for c in tabela.columns if c.startswith("taxa_")]],
    }


def xgboost_do_artigo() -> XGBRegressor:
    """XGBoost com os hiperparâmetros do artigo."""
    return XGBRegressor(**XGBOOST_ARTIGO)


def loso(
    atributos: pd.DataFrame,
    alvo: pd.Series,
    participantes: pd.Series,
    fabrica: Callable[[], XGBRegressor] = xgboost_do_artigo,
) -> np.ndarray:
    """Previsão deixando um participante de fora por vez.

    Returns:
        A previsão de cada linha, feita por um modelo que nunca viu o participante dela.
    """
    previsao = np.empty(len(alvo))
    divisor = LeaveOneGroupOut().split(atributos, groups=participantes)
    for treino, teste in divisor:
        modelo = fabrica().fit(atributos.iloc[treino], alvo.iloc[treino])
        previsao[teste] = modelo.predict(atributos.iloc[teste])
    return previsao


def metricas(cafes: pd.DataFrame, alvo: str, previsao: np.ndarray) -> dict[str, float]:
    """Correlações juntando todos os cafés (como o artigo), a correlação dentro da pessoa e o MAE.

    A correlação juntada mistura a diferença entre pessoas com a diferença entre refeições. A
    correlação dentro da pessoa é a mediana, entre participantes, da correlação de Spearman
    entre o previsto e o medido nos cafés dela.
    """
    tabela = cafes.assign(previsao=previsao)
    dentro = [
        spearmanr(pessoa[alvo], pessoa["previsao"]).statistic
        for _, pessoa in tabela.groupby("participante")
        if pessoa[alvo].nunique() > 2 and pessoa["previsao"].nunique() > 1
    ]
    return {
        "pearson": float(pearsonr(tabela[alvo], previsao)[0]),
        "spearman": float(spearmanr(tabela[alvo], previsao).statistic),
        "spearman_dentro": float(np.median(dentro)),
        "mae": float((tabela[alvo] - previsao).abs().mean()),
    }


def mae_por_participante(cafes: pd.DataFrame, alvo: str, previsao: np.ndarray) -> pd.Series:
    """Erro absoluto médio de cada participante."""
    erro = (cafes[alvo] - previsao).abs()
    return erro.groupby(cafes["participante"]).mean()


def conjuntos_de_atributos(cafes: pd.DataFrame) -> dict[str, list[str]]:
    """O baseline do artigo, o artigo mais cada grupo extra e o artigo mais todos."""
    extras = grupos_extras(cafes)
    conjuntos = {"artigo": ATRIBUTOS_ARTIGO}
    conjuntos |= {f"+ {nome}": ATRIBUTOS_ARTIGO + colunas for nome, colunas in extras.items()}
    conjuntos["+ tudo"] = ATRIBUTOS_ARTIGO + [c for colunas in extras.values() for c in colunas]
    return conjuntos


def avaliar(
    cafes: pd.DataFrame, bootstrap: int = BOOTSTRAP, semente: int = SEMENTE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara o baseline do artigo com cada conjunto de atributos, na AUC e na iAUC.

    O contraste é a diferença do MAE por participante contra o artigo (negativa quer dizer
    que o conjunto errou menos), com intervalo de 95% por bootstrap sobre participantes e
    Wilcoxon pareado. O Holm corrige dentro de cada alvo.

    Returns:
        Tupla `(resultados, contrastes)`. Os resultados têm as métricas de cada conjunto e
        alvo, e os contrastes têm a mediana, o intervalo e os valores p.
    """
    rng = np.random.default_rng(semente)
    resultados, contrastes = [], []
    for alvo in ALVOS:
        erros = {}
        for nome, colunas in conjuntos_de_atributos(cafes).items():
            previsao = loso(cafes[colunas], cafes[alvo], cafes["participante"])
            resultados.append({"alvo": alvo, "conjunto": nome, **metricas(cafes, alvo, previsao)})
            erros[nome] = mae_por_participante(cafes, alvo, previsao)
        linhas = []
        for nome in list(erros)[1:]:
            diferenca = (erros[nome] - erros["artigo"]).to_numpy()
            mediana, inferior, superior = ic_mediana(diferenca, bootstrap, rng)
            linhas.append(
                {
                    "alvo": alvo,
                    "conjunto": nome,
                    "diferenca_mae": mediana,
                    "ic_inferior": inferior,
                    "ic_superior": superior,
                    "p": p_wilcoxon(diferenca),
                }
            )
        tabela = pd.DataFrame(linhas)
        tabela["p_holm"] = holm(tabela["p"].to_numpy())
        contrastes.append(tabela)
    return pd.DataFrame(resultados), pd.concat(contrastes, ignore_index=True)


def acrescentar_historico_proprio(cafes: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta a média dos cafés anteriores da própria pessoa e quantos foram.

    A média de cada café só olha os cafés anteriores ao dele, então existe na hora de prever.

    Returns:
        Os cafés em ordem de participante e instante, com `n_anteriores` e `anterior_<alvo>`.
    """
    cafes = cafes.sort_values(["participante", "inicio"]).reset_index(drop=True)
    pessoa = cafes.groupby("participante")
    cafes["n_anteriores"] = pessoa.cumcount()
    for alvo in ALVOS:
        cafes[f"anterior_{alvo}"] = pessoa[alvo].transform(lambda s: s.shift().expanding().mean())
    return cafes


def teto_do_mesmo_shake(cafes: pd.DataFrame) -> pd.DataFrame:
    """Repetibilidade do mesmo shake na mesma pessoa, que limita o que um modelo acerta.

    No protocolo, cada shake é servido duas vezes à mesma pessoa. A correlação entre as duas
    respostas é o teto da correlação juntada, e a diferença absoluta média diz o tamanho do
    ruído da própria resposta.

    Returns:
        Uma linha por alvo, com o número de pares, a correlação e a diferença absoluta média.
    """
    chave = cafes[["participante", *MACROS]].round(0).astype(int).astype(str).agg("|".join, axis=1)
    repetidos = cafes.groupby(chave).filter(lambda grupo: len(grupo) >= PAR)
    pares = repetidos.groupby(chave[repetidos.index]).head(PAR)
    linhas = []
    for alvo in ALVOS:
        valores = pares.groupby(chave[pares.index])[alvo].apply(list)
        primeiro, segundo = np.array(valores.tolist()).T
        linhas.append(
            {
                "alvo": alvo,
                "pares": len(valores),
                "correlacao": float(np.corrcoef(primeiro, segundo)[0, 1]),
                "diferenca_absoluta": float(np.abs(primeiro - segundo).mean()),
            }
        )
    return pd.DataFrame(linhas)


def avaliar_conhecida(
    cafes: pd.DataFrame, bootstrap: int = BOOTSTRAP, semente: int = SEMENTE
) -> pd.DataFrame:
    """Pessoa conhecida: o baseline do artigo contra o artigo mais o histórico da própria pessoa.

    Cada café é previsto com a média dos cafés anteriores dela como atributo. Só entram na
    avaliação os cafés com pelo menos `MINIMO_ANTERIORES` anteriores, nos dois modelos. O
    protocolo é diferente do artigo, que prevê uma pessoa que o modelo nunca viu.

    Returns:
        Uma linha por alvo e modelo, com as métricas e, no segundo, o contraste do MAE.
    """
    rng = np.random.default_rng(semente)
    avaliados = (cafes["n_anteriores"] >= MINIMO_ANTERIORES).to_numpy()
    linhas = []
    for alvo in ALVOS:
        modelos = {"artigo": ATRIBUTOS_ARTIGO, "+ histórico da pessoa": ATRIBUTOS_ARTIGO}
        modelos["+ histórico da pessoa"] = [*ATRIBUTOS_ARTIGO, f"anterior_{alvo}"]
        erros = {}
        for nome, colunas in modelos.items():
            previsao = loso(cafes[colunas], cafes[alvo], cafes["participante"])[avaliados]
            subconjunto = cafes[avaliados].reset_index(drop=True)
            linha = {"alvo": alvo, "modelo": nome, **metricas(subconjunto, alvo, previsao)}
            erros[nome] = mae_por_participante(subconjunto, alvo, previsao)
            linhas.append(linha)
        diferenca = (erros["+ histórico da pessoa"] - erros["artigo"]).to_numpy()
        mediana, inferior, superior = ic_mediana(diferenca, bootstrap, rng)
        linhas[-1] |= {
            "diferenca_mae": mediana,
            "ic_inferior": inferior,
            "ic_superior": superior,
            "p": p_wilcoxon(diferenca),
        }
    return pd.DataFrame(linhas)


def montar_cafes() -> pd.DataFrame:
    """Cafés com tudo junto, só com as linhas que têm o alvo e os atributos do artigo."""
    cafes = ler_cafes().merge(ler_bio(), on="participante")
    cafes = cafes.merge(ler_microbioma(), on="participante", how="left")
    cafes = cafes.dropna(subset=[*ALVOS, *ATRIBUTOS_ARTIGO])
    return acrescentar_historico_proprio(cafes)


def imprimir(
    cafes: pd.DataFrame,
    resultados: pd.DataFrame,
    contrastes: pd.DataFrame,
    teto: pd.DataFrame,
    conhecida: pd.DataFrame,
) -> None:
    """Escreve o relatório no terminal."""
    print(f"{len(cafes)} cafés, {cafes['participante'].nunique()} participantes\n")
    print("== Teto: o mesmo shake repetido na mesma pessoa ==")
    print(teto.round(2).to_string(index=False), "\n")
    for alvo in ALVOS:
        print(f"== {alvo.upper()} (artigo: correlação {ARTIGO[alvo]:.2f}) ==")
        tabela = resultados[resultados["alvo"] == alvo].drop(columns="alvo")
        print(tabela.round(2).to_string(index=False))
        extras = contrastes[contrastes["alvo"] == alvo].drop(columns="alvo")
        print("\nDiferença do MAE contra o artigo (negativa = erra menos):")
        print(extras.round(3).to_string(index=False), "\n")
    print("== Pessoa conhecida (protocolo diferente do artigo) ==")
    print(conhecida.round(3).to_string(index=False))


def _eixos(ax: plt.Axes) -> None:
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def desenhar_replicacao(
    resultados: pd.DataFrame, teto: pd.DataFrame, conhecida: pd.DataFrame, pasta: Path = PASTA
) -> None:
    """Correlação do artigo, da réplica, da pessoa conhecida e do teto, na AUC e na iAUC."""
    figura, eixos = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, alvo in zip(eixos, ("iauc", "auc"), strict=True):
        replica = resultados[(resultados["alvo"] == alvo) & (resultados["conjunto"] == "artigo")]
        novo = conhecida[(conhecida["alvo"] == alvo) & (conhecida["modelo"] != "artigo")]
        barras = [
            ("Artigo (publicado)", ARTIGO[alvo], AZUL),
            ("Réplica, Pearson", float(replica["pearson"].iloc[0]), LARANJA),
            ("Réplica, Spearman", float(replica["spearman"].iloc[0]), LARANJA),
            ("+ histórico da pessoa, Pearson", float(novo["pearson"].iloc[0]), AGUA),
        ]
        ax.barh([b[0] for b in barras], [b[1] for b in barras], color=[b[2] for b in barras])
        for i, (_, valor, _) in enumerate(barras):
            rotulo = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}
            ax.text(
                valor + 0.01,
                i,
                f"{valor:.2f}",
                va="center",
                fontsize=9,
                color="#191919",
                bbox=rotulo,
            )
        limite = float(teto.loc[teto["alvo"] == alvo, "correlacao"].iloc[0])
        ax.axvline(limite, color=CINZA, linestyle="--", linewidth=1.2)
        ax.text(limite, -0.62, f"teto {limite:.2f}", ha="center", fontsize=9, color=CINZA)
        ax.set_ylim(3.5, -0.9)
        ax.set_title(alvo.upper() if alvo == "auc" else "iAUC", loc="left", fontsize=11)
        ax.set_xlim(0, 1)
        _eixos(ax)
    eixos[1].set_yticklabels([])
    eixos[0].set_xlabel("Correlação entre o previsto e o medido")
    eixos[1].set_xlabel("Correlação entre o previsto e o medido")
    figura.tight_layout()
    figura.savefig(pasta / "replicacao.png", dpi=150)
    plt.close(figura)


def desenhar_extras(contrastes: pd.DataFrame, pasta: Path = PASTA) -> None:
    """Diferença do MAE de cada conjunto contra o artigo, com o intervalo de 95%."""
    figura, eixos = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, alvo in zip(eixos, ("iauc", "auc"), strict=True):
        tabela = contrastes[contrastes["alvo"] == alvo].reset_index(drop=True)
        for i, linha in tabela.iterrows():
            cor = LARANJA if linha["p_holm"] < SIGNIFICATIVO else AZUL
            ax.plot([linha["ic_inferior"], linha["ic_superior"]], [i, i], color=cor, linewidth=2)
            ax.plot(linha["diferenca_mae"], i, "o", color=cor, markersize=7)
        ax.axvline(0, color=CINZA, linewidth=1)
        ax.set_yticks(range(len(tabela)), tabela["conjunto"])
        ax.invert_yaxis()
        ax.set_title("AUC" if alvo == "auc" else "iAUC", loc="left", fontsize=11)
        ax.set_xlabel("Diferença do MAE contra o artigo (mg/dL·min)\nabaixo de zero erra menos")
        _eixos(ax)
    eixos[1].set_yticklabels([])
    figura.text(0.99, 0.01, "laranja: Holm < 0,05", ha="right", fontsize=9, color=CINZA)
    figura.tight_layout()
    figura.savefig(pasta / "extras.png", dpi=150)
    plt.close(figura)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--semente", type=int, default=SEMENTE)
    args = parser.parse_args()

    cafes = montar_cafes()
    resultados, contrastes = avaliar(cafes, args.bootstrap, args.semente)
    teto = teto_do_mesmo_shake(cafes)
    conhecida = avaliar_conhecida(cafes, args.bootstrap, args.semente)
    PASTA.mkdir(parents=True, exist_ok=True)
    cafes.to_parquet(PASTA / "cafes.parquet")
    resultados.to_parquet(PASTA / "resultados.parquet")
    contrastes.to_parquet(PASTA / "contrastes.parquet")
    teto.to_parquet(PASTA / "teto.parquet")
    conhecida.to_parquet(PASTA / "conhecida.parquet")
    desenhar_replicacao(resultados, teto, conhecida)
    desenhar_extras(contrastes)
    imprimir(cafes, resultados, contrastes, teto, conhecida)


if __name__ == "__main__":
    main()
