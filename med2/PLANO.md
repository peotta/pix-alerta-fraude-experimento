# Rastreamento do MED 2.0 (escrito em 26/12/2026 11:53, antes de qualquer execucao)
Fora do protocolo registrado (versao 6b5d662), que nao muda. Motivo: o experimento representa o MED de 2025, em que so a primeira conta e notificada. As sementes 101 a 110 ja foram usadas em outras analises; o rastreamento ainda nao foi testado em nenhuma.

## Perguntas
1. Quanto a notificacao das contas seguintes acrescenta ao alerta da primeira conta?
2. Com o rastreamento, a consulta entre instituicoes ainda acrescenta algo?

## Regra de rastreamento
A partir da conta contestada, seguem-se as transferencias feitas depois do credito contestado, ate a abertura da contestacao e em ate 24 h do credito (HopWindow), de R$ 200 ou mais (MinTransactionAmount), sem contas de saida. Repete-se a partir de cada conta alcancada. Cada conta e notificada uma vez por caso, no instante da abertura (o manual do DICT 8.5, 20.1.4, preve envio simultaneo). O codigo nao consulta o gabarito para escolher o caminho.
- 24 h e R$ 200: exemplos da documentacao da API, usados pelo PixSim, nao valores oficiais de producao (HIPOTESE).
- Profundidade: 2 niveis alem da primeira conta no caso principal, como no PixSim (HIPOTESE); variacoes com 1 e 3.
- O algoritmo de priorizacao do DICT nao e publico. Caso principal: todas as transferencias rastreaveis. Variacao: as de maior valor, ate cobrir o valor que chegou a conta.
- Contestacoes improcedentes tambem sao rastreadas.
- Resultado apos 7 dias. Contestacao aceita: aceita para mula; para conta legitima alcancada, aceita com probabilidade 0,2 (PixSim A3.13, HIPOTESE). Contestacao rejeitada: rejeitada em todas.
- A abertura mais rapida do MED 2.0 (cerca de 1 min, contra 10) nao entra: e pequena diante da avaliacao a cada 6 h, e deixa-la fora isola o efeito do rastreamento.
- Nao se simula o bloqueio imediato, que mudaria o percurso do dinheiro.
- As notificacoes rastreadas entram em colunas separadas das notificacoes da primeira conta (o DICT informa a profundidade desde a versao 8.5).

## Comparacoes
Gradient boosting de 300 iteracoes, mesma divisao, negativas e conjunto de teste das analises complementares; floresta aleatoria como verificacao. Niveis N1, N2, N3 e N4 como em ../colaborativo/PLANO.md.
1. **Principal:** N4 com rastreamento (2 niveis) menos N4 sem rastreamento.
2. N1 com rastreamento menos N1 sem.
3. N2 menos N1 e N3 menos N1, ambos com rastreamento, e a mudanca em relacao ao mesmo ganho sem rastreamento.
Secundarias: profundidades 1 e 3; priorizacao por valor; 9,1% de aceitas (jan. a out. de 2026) no lugar de 17,7%; por tempo desde o primeiro credito; contas que receberam da vitima e so de outra mula; treino local; proporcao de positivos e negativos ja notificados no momento da decisao.

## Leitura definida antes
- "O rastreamento melhora a deteccao, na simulacao": so se o intervalo de 95% da comparacao principal ficar acima de zero.
- "A consulta continua util com o rastreamento": so se N2 menos N1, com rastreamento, ficar acima de zero.
Intervalos: mesma reamostragem de sementes e redes. Todos os resultados serao relatados. A semente 99 serve so para conferir o codigo.
Conferencia obrigatoria: C, N1, N2, N3 e N4 sem rastreamento devem reproduzir ../colaborativo/res.

## Acrescimo de 26/12/2026 12:04, depois do teste na semente 99 e antes das dez simulacoes
No teste, o ganho principal foi de 0,877 para 0,960, maior do que o de todas as outras analises. Causa provavel: o simulador nao bloqueia a conta notificada, e as contas de segundo nivel seguem recebendo por dias. Na operacao real, a notificacao leva a bloqueio de saldo e, em geral, a exame da conta, e o ganho medido em conta ja notificada e em parte artificial.
Analise acrescentada: as mesmas comparacoes so com observacoes (positivas e negativas) de contas sem nenhuma notificacao ate o momento da decisao, nem direta nem por rastreamento de 2 niveis. Os modelos sao os mesmos, sem novo treino. **Esta analise acompanha sempre a principal no relato.** Se o ganho so existir em contas ja notificadas, o texto dira isso.
