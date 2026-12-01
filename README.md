# Recomendador de glicose com CGMacros

Projeto final de Introdução à Inteligência Artificial.
Joaquim Germano Félix
jucagfbr@gmail.com
Miguel Mochizuki Silva
miguelmochizukisilva@gmail.com

O sistema recomenda refeições e caminhadas para os dias D7 a D9 de cada participante do CGMacros.
Uma rede Keras, treinada nos dias D1 a D6, prevê a glicose depois de cada refeição.
Um algoritmo genético escolhe o plano que minimiza essa previsão sem fugir muito do hábito da pessoa.

**Entrega e trabalho adicional.** O entregável da disciplina é o notebook [`projeto_final.ipynb`](projeto_final.ipynb), organizado
nas fases do CRISP-DM e com os resultados e os gráficos já gravados (como rodar, na seção 5). Este repositório é o trabalho
adicional: o pacote `glicose`, com a validação estatística, a réplica do artigo dos autores, as métricas de decisão, o
avaliador cruzado e a reotimização, que sustentam os resultados das seções 3 e 4.

## Sumário

1. [Objetivos](#1-objetivos)
2. [Metodologia](#2-metodologia)
3. [Resultados e discussão](#3-resultados-e-discussão)
4. [Considerações finais](#4-considerações-finais)
5. [Como reproduzir](#5-como-reproduzir)
6. [Organização, ferramentas e autoria](#6-organização-ferramentas-e-autoria)

## 1. Objetivos

**Objetivo geral.** Recomendar, para cada participante, um plano de refeições e caminhadas para D7 a D9 que reduza a
resposta de glicose prevista depois de cada refeição, respeitando o que a pessoa costuma comer.

**Objetivos específicos.**

1. Prever a resposta de glicose de 2 horas de cada refeição (a iAUC) com uma rede neural.
2. Medir esse simulador com rigor estatístico: pessoa nova e pessoa conhecida, intervalos de confiança e testes pareados.
3. Comparar o simulador com baselines simples e com o que os autores do CGMacros reportam para a mesma base.
4. Otimizar o plano com um algoritmo genético e checar o quanto ele explora os defeitos do simulador, reavaliando o
   plano com um segundo modelo (o avaliador cruzado).
5. Medir a qualidade da decisão que o simulador sustenta, e não só o erro de cada previsão: se ele ordena as refeições
   da mesma pessoa e se escolhe bem entre elas (acerto de par, acerto do melhor e regret).

**O que o trabalho não afirma.** Os ganhos do plano são previsões do simulador. Nenhum plano foi testado em pessoas, e o
sistema não é uma recomendação clínica.

## 2. Metodologia

### 2.1 A base de dados

O [CGMacros 1.0.0](https://physionet.org/content/cgmacros/1.0.0/) (Das et al., *Scientific Data* 12:1557, 2025,
[doi:10.1038/s41597-025-05851-7](https://doi.org/10.1038/s41597-025-05851-7)) reúne 45 adultos, 15 saudáveis, 16 com
pré-diabetes e 14 com diabetes tipo 2, durante 10 dias de vida livre.

| Dado | Conteúdo |
|---|---|
| Glicose | Dois sensores: Dexcom G6 (leitura a cada 5 min) e FreeStyle Libre Pro (a cada 15 min), interpolados a 1 min no CSV |
| Refeições | Café, almoço e jantar, com carboidrato, proteína, gordura, fibra, kcal e foto, registrados no MyFitnessPal |
| Atividade | METs e frequência cardíaca do Fitbit Sense |
| Perfil | Idade, sexo, IMC, HbA1c, glicose e insulina de jejum, lipídios, 1979 taxas do microbioma e 22 escores de saúde intestinal |

O protocolo é controlado. Os cafés são shakes de proteína com 10 composições fixas, iguais para todos, e os almoços vêm de
uma mesma rede de restaurantes, com composições desenhadas para cobrir faixas de macros. Só o jantar é livre. Cada refeição
fica a pelo menos 3 horas da anterior, com só água ou café sem açúcar no intervalo.

Neste trabalho, o participante 7 sai (grade de 3 minutos em vez de 1). Das refeições restantes, ficam as de janelas limpas
e com cobertura mínima de 90% do sensor: 1086 refeições de 44 participantes em D1 a D9, 357 delas (de 43 participantes) em D7 a D9.

### 2.2 Variável-alvo

A variável-alvo é a **iAUC de 2 horas** do Dexcom, em mg/dL·min: a área da curva de glicose acima da glicose de base
(a última leitura real antes da refeição), por trapézios, nas 2 horas seguintes. Valores abaixo da base não contam.
Na base do estudo, a mediana é 2503 e a média 3494 (desvio-padrão 3411), com cauda longa à direita.

O artigo dos autores usa também a **AUC** absoluta, que inclui o nível de glicose da pessoa, e o sensor Libre.
A réplica da seção 3.1 usa os dois alvos nas mesmas condições deles.

### 2.3 Modelagem

- **Simulador.** Um conjunto de 5 redes Keras prevê a iAUC como `base + sensibilidade·carbo − benefício·caminhada`,
  com as três parcelas aprendidas a partir de macros, glicose pré-refeição, atividade, horário e perfil da pessoa.
  A perda é o MAE e o otimizador é o SGD.
- **Cardápio e plano.** O cardápio tem pratos reais deduplicados e filtrados. Um plano são 9 refeições (3 dias × 3 tipos)
  mais a caminhada depois de cada uma, limitada a 30 minutos.
- **Otimização.** Um algoritmo genético minimiza a iAUC prevista com uma aptidão ponderada que penaliza a faixa de kcal, a
  proteína mínima e a distância ao hábito da pessoa. O NSGA-II calcula a frente de Pareto com os mesmos operadores.

### 2.4 Baselines

| Baseline | O que faz |
|---|---|
| Média da pessoa | Repete a média de D1 a D6 da própria pessoa |
| Regressão linear | iAUC contra o carboidrato, sem mais atributos |
| XGBoost | 300 árvores de profundidade 3, perda absoluta, todos os atributos |
| **Artigo (baseline dos autores)** | XGBoost com 80 árvores de profundidade 1, taxa 0,2 e L1 = 1, sobre macros, glicose de base e exames, um participante fora por vez, só nos cafés |
| Busca aleatória, menos carbo, hábito, ótimo exato | Baselines do plano, comparados ao AG na seção 3.5 |

### 2.5 Protocolo de avaliação e métricas

O **cenário ii (pessoa nova)** usa o GroupKFold por participante, repetido 5 vezes com partições diferentes. O
**cenário i (pessoa conhecida)** treina em D1 a D6 de todos e testa em D7 a D9 de todos. Em ambos, o teste é D7 a D9.

- **MAE** é a métrica principal, e o **RMSE** é a segunda família. Viés, erro da soma de D9 e correlação de Pearson são
  descritivos.
- A unidade estatística é o **participante**. O intervalo de 95% vem de bootstrap sobre participantes (10 000
  reamostragens), e os testes são Wilcoxon pareados com correção de Holm dentro de cada métrica.
- A **calibração** compara o desvio entre as 5 redes com o erro real.
- Na réplica do artigo, as métricas são as dele (correlação juntando todas as refeições) e, além delas, a correlação
  **dentro da pessoa**, que é o que um recomendador usa para ordenar refeições da mesma pessoa.

### 2.6 Métricas de decisão

O MAE mede o erro de cada previsão, mas o recomendador **escolhe**. Um modelo que erra sempre o mesmo valor ordena as
refeições perfeitamente, e um modelo com MAE menor pode errar a ordem de refeições próximas. As medidas abaixo avaliam
a escolha. Elas vêm da literatura de ranking e da de otimização guiada por previsão (*decision-focused learning*).

**Conjunto de decisão.** Para cada participante $p$ e tipo de refeição $\tau$, o conjunto $S_{p,\tau}$ reúne as refeições
de D7 a D9 (cerca de 3), com iAUC medida $y_i$ e prevista $\hat{y}_i$. O modelo escolhe $\hat{\imath} = \arg\min_i \hat{y}_i$, e a
melhor refeição é $i^\star = \arg\min_i y_i$.

| Medida | Definição | Referência e acaso |
|---|---|---|
| **Acerto de par** | $A = \frac{1}{\lvert P \rvert} \sum_{(i,j) \in P} \left[ \mathbb{1}(\hat{y}_i < \hat{y}_j \Leftrightarrow y_i < y_j) \right]$, com $P$ os pares de $S$ com $y_i \neq y_j$ e empate na previsão valendo $\tfrac{1}{2}$ | Concordância de Harrell (1982), o C-index. Sem empates, $\tau = 2A - 1$ (tau de Kendall, 1938). Acaso: 0,5 |
| **Acerto do melhor (top-1)** | Fração dos conjuntos em que $\hat{\imath} = i^\star$ | Taxa de acerto (*hit rate*) com $k = 1$. Acaso: $1/\lvert S \rvert$ (0,35 nos nossos conjuntos) |
| **Regret** | $R(S) = y_{\hat{\imath}} - \min_j y_j$, em mg/dL·min | Regret de decisão (Elmachtoub e Grigas, 2022; revisão em Mandi et al., 2024). Acaso: $\bar{y} - \min_j y_j$ |
| **Regret evitado** | $1 - \mathbb{E}[R] \,/\, \mathbb{E}[R_{\text{acaso}}]$ | 0 = escolher ao acaso, 1 = sempre a melhor |

- O acerto de par também sai restrito aos pares com diferença medida acima de 1000 mg/dL·min. O corte é arbitrário e
  serve de sensibilidade (a diferença média entre duas repetições do mesmo shake é de ~1800).
- Os empates na previsão se resolvem em média, como se o desempate fosse sorteado, então nada depende de semente.
  O baseline da média da pessoa prevê um valor constante, e por isso é o acaso por construção.
- Não usamos o NDCG (Järvelin e Kekäläinen, 2002) nem o top-$k$ com $k > 1$: com cerca de 3 refeições por conjunto, eles
  ficam degenerados.
- A unidade estatística é o participante. Os intervalos de 95% vêm de bootstrap sobre participantes (razão das somas
  entre participantes). Os contrastes entre modelos usam a média das diferenças pareadas por participante, com
  Wilcoxon e correção de Holm dentro de cada medida.
- **Limite do desenho:** os conjuntos são refeições que a pessoa de fato comeu, em dias e horários diferentes, e não
  alternativas do cardápio para o mesmo momento. A medida é observacional e não é um regret contrafactual.

### 2.7 Avaliador cruzado do plano

O AG minimiza a iAUC de D9 prevista pela rede, e por isso pode escolher planos que só a rede acha bons. O avaliador
cruzado reavalia os mesmos planos com um XGBoost (o do baseline, treinado em D1 a D6 com os mesmos atributos) que não
guiou a busca. Para cada participante e estratégia, a iAUC de D9 é a soma das três refeições do dia, com média entre as
10 sementes. O contraste é o AG menos cada referência, pareado por participante, com bootstrap, Wilcoxon e Holm dentro
de cada avaliador. O **otimismo** da rede é `iAUC da rede − iAUC do XGBoost`, em mediana por estratégia.

O limite é que os dois modelos vêm dos mesmos dados e dos mesmos atributos. O cruzamento testa a robustez ao modelo e não
mede a glicose de quem seguisse o plano.

**Reotimização.** Para ver se o AG passa a heurística de menos carbo e caminhada máxima quando o juiz é outro modelo, o AG
e a busca aleatória (com o mesmo número de avaliações) rodam de novo com o XGBoost no lugar da rede, em 10 sementes. Cada
plano é medido nos dois modelos: o que guiou a busca e o que não guiou.

## 3. Resultados e discussão

### 3.1 Réplica da validação técnica dos autores

Os autores validam a base prevendo a AUC e a iAUC dos cafés com XGBoost, deixando um participante de fora por vez.
`glicose.replicacao` refaz essa conta com os mesmos hiperparâmetros e atributos (419 cafés de 44 participantes, sensor
Libre).

![Correlação do artigo, da réplica e do teto](docs/figuras/replicacao.png)

| Estudo | Participantes | Alvo | Correlação |
|---|---|---|---|
| Zeevi et al. (2015), coorte principal | 800 | iAUC | ρ = 0,68 |
| Zeevi et al. (2015), validação | 100 | iAUC | ρ = 0,70 |
| Mendes-Soares et al. (2019) | 327 | iAUC | ρ = 0,62 |
| Autores do CGMacros | 45 | iAUC dos cafés | ρ = 0,64 |
| Autores do CGMacros | 45 | AUC dos cafés | 0,89 |
| **Réplica deste trabalho** | 44 | iAUC dos cafés | Spearman 0,67 · Pearson 0,62 |
| **Réplica deste trabalho** | 44 | AUC dos cafés | Spearman 0,87 · Pearson 0,83 |
| Este trabalho, simulador em D7 a D9 (todas as refeições) | 43 | iAUC | Pearson 0,58 |

Os três primeiros números são os citados no artigo dos autores. O da AUC deles é rotulado Pearson no texto e ρ na figura, e
a escala da AUC no gráfico deles (até 4×10⁴) não bate com a nossa (média de 1,7×10⁴ numa janela de 2 horas). Por isso a
diferença de 0,06 a 0,07 na AUC fica sem explicação fechada.

**A iAUC replica.** O Spearman de 0,67 fica ao lado do ρ de 0,64 deles, e a importância dos atributos também: a glicose
de jejum e o carbo vêm primeiro na iAUC, e a glicose de base, o jejum e o carbo na AUC.

**O número alto é, em boa parte, diferença entre pessoas.** A correlação juntada mistura quem é a pessoa com o que ela
comeu. Uma previsão que só usa a média da própria pessoa já tem 0,93 na AUC e 0,81 na iAUC. Dentro da pessoa, o Spearman
mediano do modelo cai para **0,61 na AUC e 0,62 na iAUC**.

**Há um teto de repetibilidade.** No protocolo, cada shake é servido duas vezes à mesma pessoa. Entre 170 pares do mesmo
shake, a correlação entre as duas respostas é de **0,81 na iAUC e 0,91 na AUC**. A AUC dos autores (0,89) já está perto
do teto, e a iAUC (0,64) tem folga.

### 3.2 O restante da base melhora o baseline dos autores?

Acrescentamos ao baseline, um grupo por vez e todos juntos, o que existe antes da refeição: o segundo sensor (Dexcom), o
histórico de glicose de 24 horas, a frequência cardíaca e os METs, o horário, os escores de saúde intestinal e o microbioma
(riqueza e as 20 taxas mais comuns). As leituras de glicose usam só valores reais até o instante da refeição, porque a
interpolação minuto a minuto mistura leituras futuras nos minutos anteriores. O modelo e os hiperparâmetros são os do artigo.

![Diferença do MAE de cada conjunto contra o artigo](docs/figuras/extras.png)

Nenhum grupo reduz o erro. Na iAUC, a saúde intestinal piora o MAE em 24 mg/dL·min (IC 95% de 6 a 31, Holm 0,03), e
"tudo" o piora em 63 (IC de 30 a 146, Holm 0,03). Nos demais, o intervalo inclui zero. Com 44 pessoas, árvores rasas não
tiram proveito de dezenas de colunas novas, e a correlação dentro da pessoa não muda de forma relevante.

**O que ajuda é conhecer a pessoa.** Quando cada café é previsto com a média dos cafés anteriores dela como atributo (só
os cafés com pelo menos 2 anteriores, nos dois modelos), a correlação da iAUC vai de 0,62 para **0,74** e o MAE cai de 2004
para 1727 (diferença de −141, IC de −324 a −25, Wilcoxon p = 0,004). Na AUC, a correlação vai de 0,83 para 0,87 e o MAE de
2329 para 2104. O protocolo é outro, o de uma pessoa que o modelo já viu, e a comparação não vale contra o 0,64 dos
autores. O ganho também é entre pessoas: o Spearman dentro da pessoa cai de 0,62 para 0,55 na iAUC.

### 3.3 O simulador: pessoa nova e pessoa conhecida

A validação compara a rede com os baselines em D7 a D9, em 43 participantes. A tabela traz a diferença mediana do MAE por
participante (negativa quer dizer que a rede erra menos), o intervalo de 95% e o p com Holm.

![Contrastes do simulador](docs/figuras/contrastes.png)

| Contraste | Diferença | IC 95% | p (Holm) |
|---|---|---|---|
| Rede contra XGBoost, pessoa nova | −35 | −133 a 78 | 0,57 |
| Rede contra XGBoost, pessoa conhecida | +74 | −13 a 114 | 0,57 |
| Rede contra média da pessoa, pessoa nova | −240 | −414 a 16 | 0,023 |
| Rede contra média da pessoa, pessoa conhecida | −328 | −573 a −224 | 10⁻⁶ |
| Rede contra regressão linear, pessoa nova | −532 | −851 a −278 | 7×10⁻⁵ |
| Pessoa conhecida contra nova (rede) | −167 | −230 a −76 | 3×10⁻⁷ |
| Perda MSE contra MAE | +59 | −7 a 102 | 0,17 |
| Perda Huber contra MAE | +26 | −12 a 57 | 0,32 |

- **A rede empata com o XGBoost.** A vantagem da rede sobre o linear e sobre a média é real, e a perda MAE não perde para
  MSE nem para Huber. O MAE mediano por participante é 1590 (pessoa nova) e 1470 (pessoa conhecida).
- **Conhecer a pessoa ajuda de forma robusta.** É o mesmo achado do café na seção 3.2.
- **O erro absoluto é grande.** O MAE geral é 1783 mg/dL·min, cerca de 20% abaixo de chutar a mediana (2232), com R² de
  0,33 (a média da pessoa tem 0,23). Há um piso: refeições da mesma pessoa e com macros iguais diferem, em média, 2143
  mg/dL·min. Dentro da pessoa, o Spearman mediano é de 0,58 (rede) e 0,67 (XGBoost).
- **A incerteza do conjunto é otimista.** A cobertura de ±1 desvio entre as redes é de 28% (pessoa nova) e 21% (conhecida),
  contra os 68% esperados, e o Spearman entre o desvio e o erro é de 0,19 e 0,31.

![Calibração da incerteza](docs/figuras/calibracao.png)

### 3.4 O erro alto atrapalha a decisão?

Com as previsões da validação (120 conjuntos de decisão de 42 participantes, a maioria com 3 refeições), as medidas da seção 2.6 mostram que não
tanto quanto o MAE sugere. Cada célula é o valor com o intervalo de 95%.

![Acerto de par, acerto do melhor e regret evitado](docs/figuras/decisao.png)

Pessoa nova:

| Modelo | Acerto de par | Acerto do melhor | Regret (mg/dL·min) | Regret evitado |
|---|---|---|---|---|
| Rede | 0,73 [0,68, 0,77] | 0,64 [0,55, 0,72] | 669 [449, 921] | 0,61 [0,47, 0,74] |
| XGBoost | 0,72 [0,67, 0,76] | 0,63 [0,54, 0,72] | 644 [407, 931] | 0,62 [0,46, 0,76] |
| Regressão linear | 0,66 [0,61, 0,71] | 0,59 [0,49, 0,68] | 843 [611, 1089] | 0,51 [0,37, 0,63] |
| Média da pessoa (= acaso) | 0,50 | 0,35 | 1704 [1418, 2031] | 0 |

Pessoa conhecida:

| Modelo | Acerto de par | Acerto do melhor | Regret (mg/dL·min) | Regret evitado |
|---|---|---|---|---|
| Rede | 0,74 [0,69, 0,79] | 0,65 [0,56, 0,74] | 580 [374, 810] | 0,66 [0,53, 0,78] |
| XGBoost | 0,70 [0,65, 0,76] | 0,58 [0,49, 0,67] | 784 [507, 1106] | 0,54 [0,38, 0,69] |
| Regressão linear | 0,66 [0,61, 0,71] | 0,59 [0,50, 0,68] | 843 [609, 1090] | 0,51 [0,37, 0,64] |
| Média da pessoa (= acaso) | 0,50 | 0,35 | 1704 [1417, 2032] | 0 |

- **A rede decide bem acima do acaso.** Ela acerta 73% dos pares na pessoa nova (77% entre os pares com diferença acima
  de 1000 mg/dL·min), escolhe a melhor refeição em 64% dos conjuntos contra 35% do acaso e evita 61% do regret.
- **Contra o acaso, a diferença é grande.** O regret cai em média 1029 mg/dL·min (IC de −1362 a −718) na pessoa nova e
  1115 (IC de −1450 a −818) na conhecida, e o acerto de par sobe 0,23 e 0,25 (Holm < 0,001 nos dois).
- **Contra a regressão linear, a rede ordena melhor.** O acerto de par é 0,066 maior na pessoa nova (IC de 0,028 a 0,101,
  Holm 0,011) e 0,083 na conhecida (IC de 0,042 a 0,122, Holm 0,004). No regret, a diferença não resiste à correção
  (Holm 0,46 e 0,10).
- **Contra o XGBoost, não há diferença.** Na pessoa nova, o acerto de par difere em +0,009 (IC de −0,040 a 0,063) e o
  regret em +30 (IC de −260 a 262). Na pessoa conhecida, a rede leva vantagem aparente (+0,034 no acerto de par,
  −189 no regret), mas os intervalos incluem zero (Holm 0,31 e 0,46).
- **Conhecer a pessoa pouco muda a decisão.** O regret da rede cai 86 (IC de −200 a −3, Holm 0,46) e o acerto de par
  sobe 0,017 (IC de 0,004 a 0,032, Holm 0,08). A vantagem de conhecer a pessoa, clara no MAE, não aparece de forma
  robusta na escolha.

### 3.5 O plano e o que o simulador deixa explorar

Nos 40 participantes com D7 a D9 completos, o AG chega perto do ótimo exato e vence a busca aleatória. A tabela traz a
iAUC prevista de D9 (mg/dL·min), média por pessoa em cada grupo. Os valores são os da rodada documentada na PR #7. Para
refazer, rode `experimentos`.

| Estratégia | Saudável (14) | Pré-diabetes (13) | DM2 (13) |
|---|---|---|---|
| D9 real | 6331 | 9286 | 12 746 |
| Hábito | 8252 | 10 626 | 15 773 |
| Menos carbo | 2974 | 4325 | 8400 |
| Busca aleatória | 1857 | 3371 | 7055 |
| **AG** | **1108** | **2459** | **5803** |
| NSGA-II (joelho) | 2323 | 4160 | 8028 |
| Ótimo exato | 841 | 2098 | 5466 |

O AG vence a busca aleatória em aptidão em 99,8% das execuções e fica 8,6% acima do ótimo exato na mediana. Mas os
ganhos são previsões do simulador, e as análises da PR #9 mostram onde ele engana:

- **Sem as travas do cardápio, o AG engana a rede.** A iAUC prevista do plano sem travas tem mediana 0, contra 1959 do
  ótimo com travas, porque 92% das refeições caem fora da faixa de macros do treino.
- **O horário livre explora um efeito falso.** O AG move as refeições em mediana 2,7 h e a previsão cai 8%, mas fica 22
  acima do ótimo no horário do hábito. O horário fica fixo por padrão.
- **A personalização é fraca.** Os 40 planos ótimos são só 8 dias diferentes, e o próprio plano é estritamente o melhor
  para o dono em 3 de 40 casos.

### 3.6 O ganho do plano resiste a outro avaliador?

Refiz `experimentos` (40 participantes, 10 sementes) e reavaliei os planos com o XGBoost. A tabela traz a mediana entre
participantes da iAUC de D9 (mg/dL·min). A linha "real" cobre só os 17 participantes com D9 comparável com um plano.
Os valores diferem dos da seção 3.5, que são médias por grupo da rodada da PR #7.

![iAUC de D9 por estratégia, na rede e no XGBoost](docs/figuras/avaliador_cruzado.png)

| Estratégia | Rede (guiou) | XGBoost | Otimismo da rede |
|---|---|---|---|
| D9 real (17) | 9285 | 8668 | +151 |
| Hábito | 10 972 | 11 243 | −487 |
| Menos carbo | 4028 | 4448 | −244 |
| NSGA-II (joelho) | 4085 | 5511 | −1245 |
| Busca aleatória | 3171 | 3787 | −1204 |
| **AG** | **2298** | **3477** | **−1428** |
| Menos carbo e caminhada máxima | 2165 | 3468 | −1329 |
| Ótimo exato | 1961 | 3573 | −1875 |

Diferença da iAUC de D9 do AG contra cada referência (mediana por participante, intervalo de 95%). Negativa quer dizer
que o AG reduz a iAUC:

| Referência | Rede | XGBoost | Participantes em que o AG é menor (XGBoost) |
|---|---|---|---|
| Hábito | −8311 [−8887, −7595] | −7008 [−7531, −6261] | 40 de 40 |
| D9 real (17) | −6385 [−7664, −5726] | −4070 [−5912, −2651] | 17 de 17 |
| Busca aleatória | −938 [−1076, −803] | −315 [−510, −177] | 90% |
| Menos carbo e caminhada máxima | −21 [−175, 130] | +97 [−98, 307] | 45% |

- **O ganho sobre o hábito, o comportamento real e a busca aleatória resiste ao XGBoost.** Os intervalos não incluem
  zero nos dois avaliadores (Holm < 0,001). O ganho sobre o hábito cai de −8311 para −7008, e sobre a busca aleatória de
  −938 para −315.
- **A rede é mais otimista que o XGBoost com os planos de mais caminhada e menos carbo.** Em mediana, ela prevê uma iAUC
  de D9 bem menor que a do XGBoost nesses planos, e o otimismo do AG (−1428) passa o da busca aleatória (−1204) por
  pouco. Há sinal de que o AG explora a rede, mas a maior parte do otimismo aparece em qualquer plano desse tipo.
- **O AG não supera a heurística simples.** O plano de menos carbo com a caminhada no máximo empata com o AG nos dois
  avaliadores (Holm 0,36 e 0,18). O que o AG acrescenta além dela, dentro do cardápio, o avaliador não detecta.
- **O ótimo da rede não é o do XGBoost.** O ótimo exato tem 1961 na rede e 3573 no XGBoost, pior que o AG (3477).

### 3.7 O AG guiado pelo XGBoost passa a heurística?

Reotimizei o AG e a busca aleatória com o XGBoost no lugar da rede (40 participantes, 10 sementes) e medi cada plano nos
dois modelos. A tabela traz a mediana entre participantes da iAUC de D9 (mg/dL·min). Quando o modelo que mede é o que guiou
a busca, ele é favorecido, e por isso a leitura cruza os dois.

![iAUC de D9 por estratégia, com a rede e o XGBoost guiando](docs/figuras/reotimizacao.png)

| Plano | Medido pela rede | Medido pelo XGBoost |
|---|---|---|
| AG guiado pela rede | 2298 | 3477 |
| AG guiado pelo XGBoost | 3791 | 3034 |
| Busca aleatória guiada pela rede | 3171 | 3787 |
| Busca aleatória guiada pelo XGBoost | 4247 | 3172 |
| Menos carbo e caminhada máxima | 2165 | 3468 |
| Hábito | 10 972 | 11 243 |

Diferença da iAUC de D9 do AG guiado pelo XGBoost contra cada referência (mediana por participante, intervalo de 95%).
Negativa quer dizer que ele reduz a iAUC:

| Referência | Medido pelo XGBoost (guiou) | Medido pela rede (não guiou) |
|---|---|---|
| Menos carbo e caminhada máxima | −399 [−545, −194] | +1430 [1144, 1641] |
| AG guiado pela rede | −526 [−654, −404] | +1169 [1028, 1637] |
| Busca aleatória guiada pelo XGBoost | −316 [−390, −235] | −430 [−531, −293] |
| Hábito | −7425 [−8164, −6684] | −7228 [−7571, −6380] |

Todos os contrastes têm Holm < 0,001.

- **Com o XGBoost guiando e medindo, o AG passa a heurística** (−399, melhor em 82% dos participantes). Mas é o modelo
  julgando o plano que ele mesmo escolheu.
- **A rede, que não o guiou, vê o oposto.** O plano do AG guiado pelo XGBoost fica 1430 acima da heurística (melhor em 2%
  dos participantes) e 1169 acima do AG guiado pela rede. A vantagem do AG sobre a heurística é específica do modelo que
  o guiou.
- **A heurística é a mais estável.** Ela fica entre os melhores planos nos dois modelos (2165 na rede e 3468 no XGBoost),
  sem depender de qual modelo busca. É o que não precisa do modelo: pouco carbo e muita caminhada.
- **Parte do ganho do AG é dos dados, não do modelo.** O plano do AG guiado pelo XGBoost ainda vence a busca aleatória
  guiada por ele quando a rede mede (−430, melhor em 80% dos participantes), e todos os planos reduzem a iAUC do hábito em
  mais de 7000.
- **O AG fica mais perto do hábito.** A distância ao hábito (a medida do AG) tem mediana 1,2 no AG guiado pela rede e 1,1 no
  guiado pelo XGBoost, contra 2,4 da heurística. Com a mesma iAUC prevista, o AG muda menos o que a pessoa come.

### 3.8 Discussão

1. **O erro é do tamanho que a literatura mostra.** O ρ de 0,64 dos autores e o 0,67 da réplica coincidem, e o simulador
   em D7 a D9 (Pearson 0,58) cobre refeições bem mais variadas que os shakes do café.
2. **O número bom dos autores vem de diferença entre pessoas.** Medir dentro da pessoa mostra o que de fato ordena as
   refeições dela. O Spearman de 0,58 a 0,67 é o resultado defensável, e o recomendador depende dele.
3. **Mais colunas não ajudam com 44 pessoas.** O que reduz o erro é conhecer a pessoa, e os dias de hábito do próprio
   participante já entram no treino na pessoa conhecida.
4. **O erro alto não impede escolhas boas.** A rede acerta 73% dos pares e evita 61% do regret, e o MAE por refeição não
   mostra isso. A decisão também desfaz a diferença que o MAE deixa em aberto entre a rede e o XGBoost: na escolha, eles
   empatam. O que o recomendador precisa, ordenar refeições da mesma pessoa, a base sustenta melhor do que prever o valor.
5. **A conclusão sobre o plano depende do simulador, mas não só da rede.** O AG explora o que a rede promete onde ela
   extrapola, e só as travas (cardápio, horário e distância ao hábito) seguram esse ganho. O avaliador cruzado confirma
   o ganho sobre o hábito e sobre a busca aleatória, mas mostra que o AG não passa da heurística de menos carbo com
   caminhada máxima, e que a rede promete cerca de 1400 mg/dL·min a menos do que o XGBoost vê. Reotimizando com o XGBoost,
   o AG passa a heurística só pelo modelo que o guiou (−399), e a rede mede o plano dele 1430 acima. O que sobrevive aos
   dois modelos é o pouco carbo, a caminhada e a distância menor ao hábito do AG.

## 4. Considerações finais

**Conclusões.**

- Uma rede com estrutura monotônica empata em acurácia com o XGBoost, e o que a justifica é a estrutura, não a precisão.
- O erro por refeição tem um piso alto, e a validação do trabalho o mede com intervalos e testes pareados.
- Apesar do erro, a rede ordena bem as refeições da mesma pessoa (73% dos pares) e evita 61% do regret contra o acaso.
- O AG reduz a iAUC prevista e se mantém perto do ótimo exato, desde que as travas do cardápio estejam ligadas. O ganho
  sobre o hábito e a busca aleatória resiste a um segundo modelo, mas o AG empata com a heurística de menos carbo e
  caminhada máxima. Guiado pelo XGBoost, ele passa a heurística só quando o XGBoost mede, e a rede mede o plano dele
  pior.
- Replicamos a validação dos autores e vemos que o desempenho deles vem sobretudo da diferença entre pessoas.

**Limitações.**

- São 44 pessoas, de um único estudo em protocolo controlado (cafés e almoços padronizados). O resultado pode não valer
  fora dele.
- Nenhum plano foi testado em pessoas. A avaliação usa a rede e um XGBoost treinados nos mesmos dados, e o efeito da
  caminhada que os dois aprendem vem de dados observacionais.
- A rodada completa da validação foi feita uma vez, com a semente 0, e a réplica usa uma única divisão de cada alvo.
- O cenário "pessoa nova" não é cold-start: as features de perfil vêm de D1 a D6 da própria pessoa de teste.
- O contraste "rede contra média, pessoa nova" tem IC e Wilcoxon discordando (Holm 0,023 com IC que inclui zero).
- As medidas de decisão usam refeições realmente comidas, em dias e horários diferentes, e não alternativas do cardápio
  para o mesmo momento. Há cerca de 3 refeições por conjunto e 120 conjuntos, e a diferença entre rede e XGBoost não é
  resolvida com esse tamanho.

**Trabalhos futuros.**

- Medir a glicose de quem segue o plano, a única avaliação que não depende de um modelo.
- Medir o regret com alternativas reais do cardápio para o mesmo momento, o que pede um experimento e não só dados
  observacionais.
- Prever a curva de glicose com histórico e encadear as refeições do plano com uma GRU ficam como extensões. O teste
  com atributos da refeição anterior (XGBoost) deu um efeito pequeno e inconclusivo (−49 mg/dL·min no MAE, IC de −105 a 28).
- Ajuste fino da rede por pessoa, com os dias de hábito dela.
- Testar se as fotos explicam a variação entre refeições de macros iguais, nos jantares livres, onde o rótulo dos macros
  é menos confiável. A foto ainda não entra no modelo.
- Usar o desvio entre as redes na aptidão do AG, depois de calibrá-lo.

### Referências

- Das, A., Kerr, D., Glanz, N., Bevier, W., Santiago, R., Gutierrez-Osuna, R., Mortazavi, B. J. CGMacros: a pilot scientific
  dataset for personalized nutrition and diet monitoring. *Scientific Data* 12:1557, 2025.
- Zeevi, D. et al. Personalized nutrition by prediction of glycemic responses. *Cell* 163(5):1079-1094, 2015.
- Mendes-Soares, H. et al. Model of personalized postprandial glycemic response to food developed for an Israeli cohort
  predicts responses in Midwestern American individuals. *The American Journal of Clinical Nutrition* 110:63-75, 2019.
- Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L., Rosati, R. A. Evaluating the yield of medical tests. *JAMA*
  247(18):2543-2546, 1982.
- Kendall, M. G. A new measure of rank correlation. *Biometrika* 30(1-2):81-93, 1938.
- Järvelin, K., Kekäläinen, J. Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information
  Systems* 20(4):422-446, 2002.
- Elmachtoub, A. N., Grigas, P. Smart "Predict, then Optimize". *Management Science* 68(1):9-26, 2022.
- Mandi, J. et al. Decision-focused learning: foundations, state of the art, benchmark and future opportunities.
  *Journal of Artificial Intelligence Research* 80, 2024.

**Dados e licença.** O CGMacros é distribuído sob CC BY-NC-SA 4.0 (uso não comercial, com compartilhamento pela mesma
licença). Cite Das et al. (2025) e a PhysioNet ao usar a base. Neste repositório, o **código** é MIT (`LICENSE`), e as
**figuras e tabelas** derivadas da base seguem a CC BY-NC-SA 4.0 (`docs/LICENSE.md`). O `CITATION.cff` traz como citar o
trabalho. Os dados não são redistribuídos aqui: cada pessoa os baixa do PhysioNet.

## 5. Como reproduzir

### Prepare o ambiente

O projeto usa Python 3.12 e o [uv](https://docs.astral.sh/uv/).
O TensorFlow estável ainda não tem versão para Python 3.14, e o Keras usa o TensorFlow como backend.

```sh
uv sync
```

### Baixe os dados

Os dados vêm do [CGMacros 1.0.0 no PhysioNet](https://physionet.org/content/cgmacros/1.0.0/).
O script baixa o zip de 657 MB, confere o SHA-256 oficial e extrai os CSVs e as fotos.

```sh
export GLICOSE_DADOS=~/dados/cgmacros
uv run python scripts/baixar_dados.py
```

A última linha deve ser `45 participantes, 3454 fotos, checksum ok`.
Sem `GLICOSE_DADOS`, os dados vão para `data/`, que o git ignora.
Se o zip já existe com o checksum certo, o script não baixa de novo.
Se o checksum não confere, o script sai com erro e não extrai nada. Nesse caso, apague o zip e rode de novo.

### Rode o notebook (entrega)

O notebook `projeto_final.ipynb` segue as seis fases do CRISP-DM: entendimento do negócio e dos dados, preparação,
modelagem, avaliação e implantação, mais uma seção de limitações. Ele traz uma versão enxuta do projeto (a rede Keras, o
algoritmo genético e os baselines de modelo e de plano) e roda sozinho, sem importar o pacote `glicose`.

```sh
uv sync
uv run jupyter lab projeto_final.ipynb
```

Na célula de parâmetros, aponte `DADOS` para a pasta que contém `CGMacros/`, ou use `BAIXAR = True` para o próprio notebook
baixar os dados (657 MB, com conferência do SHA-256). `PARTICIPANTE` e `SEMENTE` escolhem de quem é o plano e a semente.
O notebook já vem executado com o participante 1 e a semente 0. Rodar tudo leva alguns minutos, na CPU.
O valor padrão de `DADOS` é `~/dados/cgmacros`, e não o `data/` do script de download, então ajuste-o se os dados estiverem em
outro lugar. Com `BAIXAR = True`, o notebook baixa o zip mesmo que o script já tenha baixado o dele.

### Rode as etapas

As etapas abaixo rodam o pacote completo, o trabalho adicional do repositório. Cada etapa é um módulo do pacote `glicose`, e
cada módulo entra no repositório em uma PR própria, nesta ordem.

1. `uv run python -m glicose.refeicoes` monta a tabela de refeições com a iAUC de 2 horas.
2. `uv run python -m glicose.ag --falso` roda o algoritmo genético com um simulador falso.
3. `uv run python -m glicose.preparar` grava refeições, perfis e cardápio em `artefatos/`.
4. `uv run python -m glicose.nsga2 --falso` calcula a frente de Pareto com o NSGA-II.
5. `uv run python -m glicose.simulador` treina a rede Keras e compara com os baselines.
6. `uv run python -m glicose.recomendar --participante 001` recomenda o plano de D7 a D9 de um participante.
7. `uv run python -m glicose.validacao` mede o simulador com intervalos de confiança e testes pareados.
8. `uv run python -m glicose.replicacao` refaz a validação dos autores e testa o restante da base.
9. `uv run python -m glicose.decisao` mede o acerto de par, o acerto do melhor e o regret, a partir da saída de `validacao`.
10. `uv run python -m glicose.avaliador_cruzado` reavalia com o XGBoost os planos de `experimentos` (rode-o antes).
11. `uv run python -m glicose.reotimizacao` refaz o AG com o XGBoost no lugar da rede e compara (leva cerca de 10 minutos).

A validação aceita `--repeticoes` e `--perdas`. Cada perda é independente, então dá para treinar em processos separados
e juntar depois:

```sh
uv run python -m glicose.validacao --etapa treinar --perdas mse
uv run python -m glicose.validacao --etapa analisar
```

O relatório sai no terminal, e as tabelas e as figuras ficam em `artefatos/validacao/`, `artefatos/replicacao/`, `artefatos/decisao/`, `artefatos/avaliador_cruzado/` e `artefatos/reotimizacao/`. Uma
execução da validação com semente 0 e 5 repetições leva cerca de 20 minutos com as três perdas em paralelo, na CPU. A
réplica leva cerca de 20 segundos. As figuras deste README estão em `docs/figuras/`, copiadas de `artefatos/`.

### Use o contrato de dados

`src/glicose/esquema.py` define as colunas e os tipos das tabelas `refeicoes`, `dias`, `perfis` e `cardapio`.
`esquema.dados_sinteticos(n_participantes, semente)` gera tabelas pequenas nesse formato, para testar o algoritmo genético sem os dados reais.

### Rode os testes

```sh
uv run ruff check
uv run pytest -q
```

## 6. Organização, ferramentas e autoria

### Organização do projeto

```
Recomendador-Glicose/
├── docs/
│   ├── figuras/  # gráficos deste README
│   └── LICENSE.md
├── scripts/      # download dos dados
│   └── baixar_dados.py
├── src/          # código-fonte
│   └── glicose/  # pacote do projeto
│       ├── __init__.py
│       ├── ag.py
│       ├── ag_hiper.py
│       ├── avaliador_cruzado.py
│       ├── baselines_modelo.py
│       ├── cardapio.py
│       ├── decisao.py
│       ├── diferenciais.py
│       ├── esquema.py
│       ├── experimentos.py
│       ├── figuras.py
│       ├── leitura.py
│       ├── nsga2.py
│       ├── otimizadores.py
│       ├── perfil.py
│       ├── plano.py
│       ├── preparar.py
│       ├── recomendar.py
│       ├── reotimizacao.py
│       ├── refeicoes.py
│       ├── replicacao.py
│       ├── simulador.py
│       └── validacao.py
├── tests/        # testes com pytest
│   ├── test_ag.py
│   ├── test_ag_hiper.py
│   ├── test_avaliador_cruzado.py
│   ├── test_baixar_dados.py
│   ├── test_decisao.py
│   ├── test_diferenciais.py
│   ├── test_otimizadores.py
│   ├── test_perfil_cardapio.py
│   ├── test_recomendar.py
│   ├── test_reotimizacao.py
│   ├── test_refeicoes.py
│   ├── test_replicacao.py
│   ├── test_simulador.py
│   └── test_validacao.py
├── .gitignore
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
├── projeto_final.ipynb  # notebook da entrega, em CRISP-DM
├── pyproject.toml
└── README.md
```

Cada módulo de `src/glicose/` tem um docstring de abertura que diz o que ele faz e quem o escreveu.

### Ferramentas

- Python 3.12, gerenciado com [uv](https://docs.astral.sh/uv/).
- Keras 3 com TensorFlow para a rede do simulador, e XGBoost e scikit-learn para os baselines e a validação.
- pandas, NumPy, SciPy e PyArrow para as tabelas e os parquets em `artefatos/`. Matplotlib para as figuras.
- pytest para os testes e ruff para o lint, com linhas de até 100 caracteres.
- Jupyter, no grupo `dev`, para o notebook da entrega.

### Convenções de documentação

Os docstrings seguem o estilo Google, em português, e todo módulo termina o docstring com a linha `Autores:`.
O modelo completo e um exemplo estão em [CONTRIBUTING.md](CONTRIBUTING.md).

### Autoria

O projeto foi escrito por Joaquim Germano Félix e Miguel Mochizuki Silva.
O docstring de abertura de cada módulo diz quem o escreveu.
