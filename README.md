# Alerta de fraude na detecção de contas de lavagem: dados do experimento

Código e resultados de um experimento que mede o quanto o alerta de fraude da vítima ajuda a localizar as contas que recebem e dispersam o dinheiro de golpes no Pix.

**Todos os dados são sintéticos.** Nenhuma conta, pessoa ou transação é real. As transações vêm do [PixSim](https://github.com/BashirZeimarani/pixsim_public) 1.0.0, commit `7fdfc90013960f46df60c3ea01838e768e7a420a`, sem alteração do código, com uma camada acrescentada por `scripts/exp_adapta.py`.

## Conteúdo

| Caminho | Conteúdo |
|---|---|
| `scripts/` | Geração, avaliação e análise |
| `resultados/100000_<semente>/<caso>/final.json` | Resultado de cada caso: 10 sementes (101 a 110) e 8 casos |
| `resultados/log_<semente>.txt` | Registro da execução |
| `analise/` | Tabelas, hipóteses e intervalos calculados a partir dos resultados |
| `complementar/` | Análises complementares, fora do protocolo original |
| `colaborativo/` | Visão por instituição e consulta às contestações, fora do protocolo original |
| `med2/` | Rastreamento do MED 2.0, fora do protocolo original |
| `MUNDOS-SHA256SUMS` | Hashes das simulações usadas |

O nome do caso indica os parâmetros: `r` é a fração de contas de pessoas físicas com repasse legítimo, `a` é o atraso mediano do repasse em minutos e `p` é a parte das contestações rejeitadas que recai nessas contas. O caso base é `r0.05_a10_p0.5`.

As simulações (cerca de 110 MB por semente) não estão aqui, mas os scripts as geram de novo. A igualdade dos arquivos `.parquet` depende das versões das bibliotecas.

## Configurações avaliadas

| Código nos arquivos | Significado |
|---|---|
| `A`, `B`, `C` | Fluxo; mais cadastro; mais rede |
| `D`, `Dr` | C com o alerta na decisão: só contestações aceitas; aceitas e rejeitadas |
| `E`, `Er` | C com a fraude só como rótulo de treino: só aceitas; aceitas e rejeitadas |
| `regras*`, `atributo` | Linhas de base |

O número depois do código é a quantidade de contas de lavagem conhecidas no treino, e `0` significa todas. `E_0` é igual a `C_0` por construção.

## Refazer as análises

Python 3.14 e as versões de `requirements.txt`:

```
pip install -r requirements.txt
python scripts/exp_testes.py
python scripts/exp_hipoteses.py r0.05_a10_p0.5 1000 resultados/100000_1*
python scripts/exp_resumo.py tabelas r0.05_a10_p0.5 resultados/100000_1*
python scripts/exp_figura.py r0.05_a10_p0.5 1000 resultados/100000_1*
```

O shell precisa expandir o `*` (Bash, por exemplo). `exp_hipoteses.py` aceita também os outros sete casos, que têm só 50 contas conhecidas e todas.

## Refazer o experimento

A geração e a avaliação foram feitas no Windows e usam funções desse sistema para medir memória e impedir a suspensão.

1. Clonar o PixSim em `repo/`, na raiz deste repositório, e usar o commit indicado acima.
2. Rodar `python scripts/exp_roda.py <pasta de saída>`. As simulações vão para `exp/`.

São 80 casos em sequência. O pico observado foi de cerca de 2,4 GB de memória na geração. Se for interrompido, o mesmo comando retoma de onde parou.

## Análises complementares

Feitas depois dos resultados principais, que não mudaram. O plano está em `complementar/PLANO.md`, os resultados por semente em `complementar/res/` e as médias com intervalos em `complementar/analise.txt`. Um teste nas sementes 101 e 102 orientou o plano, escrito antes da execução nas dez simulações.

| Código | Significado |
|---|---|
| `orig_`, `corr_` | Divisão original; divisão em que as contas com contestação rejeitada também são sorteadas entre os conjuntos |
| `semamb_` | Avaliação sem as contas que receberam dinheiro de golpe antes das últimas 24 horas, mas não nelas |
| `semcont_`, `semambcont_` | Avaliação só com contas ainda sem contestação; o mesmo, também sem os casos ambíguos |
| `conta_` | Alvo ampliado: a conta já recebeu dinheiro de golpe em algum momento |
| `S0`, `S7`, `SU` | Contestação visível na abertura e resultado conhecido na hora, após 7 dias ou entre 0 e 7 dias |
| `A7` | Só contestações aceitas, visíveis após 7 dias |
| `C50`, `E50`, `Er50`, `E750` | 50 contas conhecidas; `E750` usa como rótulo só as aceitas já decididas após 7 dias |

Para recalcular os intervalos:

```
cd complementar
python analisa.py 1000
```

Para repetir uma semente, com a simulação já gerada em `exp/`:

```
cd complementar
python exp_complementar.py ../exp/100000_101 0.05 10 0.5 curto ../resultados/100000_101/r0.05_a10_p0.5/final.json
```

### Segundo modelo

`exp_gb.py` repete as comparações principais com *gradient boosting* (`HistGradientBoostingClassifier`). O plano está em `complementar/PLANO_GB.md`, os resultados em `complementar/res_gb/` e as médias com intervalos em `complementar/analise_gb.txt`, em que `gb_` é o segundo modelo e `rf_`, a floresta aleatória. As versões do código usadas nas dez sementes diferem só na leitura dos arquivos e no reaproveitamento do treino.

```
cd complementar
python analisa_gb.py 1000
python exp_gb.py ../exp/100000_101 0.05 10 0.5
```

O `exp_adapta.py` dessa pasta difere do de `scripts/` apenas no local em que grava os arquivos intermediários.

## Visão por instituição e rastreamento do MED 2.0

Também posteriores aos resultados principais, com *gradient boosting* e a divisão corrigida. Cada pasta traz o plano (`PLANO.md`), escrito antes da execução nas dez simulações, os resultados por semente (`res/`) e as médias com intervalos (`analise*.txt`). O plano de `med2/` recebeu um acréscimo depois do teste na semente 99, também antes das dez simulações. `colaborativo/extra.py` é uma comparação feita depois de ver os resultados.

| Código | Significado |
|---|---|
| `C`, `N4` | Rede inteira: sem alerta; com todas as contestações |
| `N0`, `N1` | Instituição isolada: sem alerta; com as contestações das próprias contas |
| `N2`, `N3` | N1 e a abertura das contestações das contrapartes; também o resultado, após 7 dias |
| `_0`, `_h1`, `_h2`, `_h3` | Sem rastreamento; com 1, 2 ou 3 níveis além da primeira conta |
| `_v2` | 2 níveis, com prioridade para as transferências de maior valor |
| `gb_`, `rf_`, `local_` | *Gradient boosting*; floresta aleatória; treino separado por instituição |
| `gb_sem_` | Avaliação só com contas ainda sem notificação, direta ou por rastreamento |
| `base_`, `p9_` (arquivos de `med2/res/`) | 17,7% de contestações aceitas; 9,1% |

Para recalcular os intervalos:

```
python colaborativo/analisa.py 1000
python colaborativo/extra.py
python med2/analisa.py base 1000
python med2/analisa.py p9 1000
```

Para repetir uma semente, com a simulação já gerada em `exp/` (a última pasta é temporária):

```
python colaborativo/colab.py exp/100000_101 complementar tmp
python med2/med2.py exp/100000_101 complementar tmp base
```

`med2.py` confere os casos sem rastreamento com os de `colaborativo/res/`.

## Limites

- A frequência de golpes é maior que a real. As medidas servem para comparar configurações, e não para estimar o desempenho em operação.
- Os parâmetros da camada de repasse legítimo são hipóteses, sem fonte pública. A proporção de contestações aceitas (17,7% em 2025) vem do [Banco Central](https://dadosabertos.bcb.gov.br/dataset/pix/resource/7eb5efdd-d4dd-47da-a74a-d93ce68ea185).
- "Só aceitas" supõe conhecido o resultado da análise na abertura da contestação, um cenário favorável ao alerta. As análises complementares testam o resultado conhecido só depois de 7 dias.
- A divisão entre oito instituições é um sorteio hipotético. A profundidade, a janela de 24 horas e o valor mínimo de R$ 200 do rastreamento também são hipóteses. O simulador não bloqueia as contas notificadas, o que pode inflar o ganho do rastreamento: convém ler os resultados junto com os de `gb_sem_`.
- A semente 99 serviu para conferir o código, e as sementes 1 e 11 a 15, para um piloto. Nenhuma entra nos resultados.

## Licenças

Código: Apache 2.0 (`LICENSE`). Resultados e análises: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O PixSim é de Bashir Zeimarani e colaboradores, sob Apache 2.0 (`LICENSE-PixSim.txt`), e não é redistribuído aqui.
