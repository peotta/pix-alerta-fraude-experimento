# Visao por instituicao e alerta compartilhado (escrito em 26/12/2026 07:03, antes da execucao nas dez simulacoes)
Fora do protocolo registrado (versao 6b5d662), que nao muda. Motivado por um piloto na semente 99 (uma semente, oito instituicoes sorteadas), em que a instituicao isolada perdeu cerca de metade do ganho do alerta e o compartilhamento o recuperou. A hipotese vem desse piloto; as sementes 101 a 110 nao foram usadas nele.

## Pergunta
Se cada instituicao puder consultar as contestacoes das contas de outras instituicoes com que seus clientes transacionam, sem ver as transacoes alheias, ela localiza melhor as contas que recebem e repassam dinheiro de golpe?

## Niveis de informacao
| Nivel | Transacoes | Contestacoes |
|---|---|---|
| N0 | so as que envolvem clientes proprios | nenhuma |
| N1 (hoje, isolada) | idem | das contas proprias: abertura e resultado apos 7 dias |
| N2 (consulta tipo DICT) | idem | N1 e abertura das contestacoes das contrapartes de outras instituicoes |
| N3 (consulta com situacao) | idem | N2 e resultado das contrapartes apos 7 dias |
| N4 (referencia teorica) | rede inteira | todas, com resultado apos 7 dias |
| C (referencia) | rede inteira | nenhuma |

A contraparte externa e vista so pelas transacoes que faz com clientes da instituicao.

## Dados e modelos
Caso base, sementes 101 a 110, divisao corrigida das analises complementares. Modelo principal: gradient boosting, 300 iteracoes (o numero escolhido em quase todos os casos anteriores), mesma amostra de negativas. Verificacao: floresta aleatoria (100 arvores, folha 3).
Oito instituicoes com 30, 20, 15, 10, 10, 5, 5 e 5% das contas, por sorteio (HIPOTESE, sem fonte).
Conferencia obrigatoria: C e N4 devem reproduzir corr_C e corr_S7 ja publicados.

## Comparacoes principais (precisao media no conjunto das instituicoes)
1. N1-N0: ganho que a instituicao obtem sozinha.
2. N2-N1: ganho da consulta. **Comparacao decisiva.**
3. N3-N2: valor de informar tambem o resultado.
4. N4-N3: o que ainda falta em relacao a rede inteira.

## Comparacoes secundarias
- N2-N1 e N3-N1 por instituicao, em grandes (15% ou mais) e pequenas (10% ou menos).
- N2-N1 nas contas que, em 24 h, receberam dinheiro de golpe direto da vitima; nas que so receberam de outra mula (dispersao); e nas que receberam de mula de outra instituicao.
- Falsos positivos por dia para alcancar 50% e 70% dos positivos.
- Mulas concentradas: metade delas nas tres menores instituicoes (HIPOTESE).
- Treino local: cada instituicao treina so com seus clientes (N1, N2 e N3), avaliado por instituicao.

## Leitura definida antes
- "A consulta melhora a deteccao no conjunto das instituicoes, na simulacao": so se o intervalo de 95% de N2-N1 ficar acima de zero.
- "Melhora para grandes e pequenas": so se isso valer nos dois grupos.
- Nao se afirma melhora de "todo o sistema financeiro": dados sinteticos, so Pix, sem custo, privacidade nem reacao dos criminosos.
Intervalos: mesma reamostragem de sementes e redes. Todos os resultados serao relatados, inclusive os desfavoraveis.
