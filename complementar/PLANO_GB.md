# Segundo modelo: gradient boosting (escrito em 25/12/2026 12:17, antes de qualquer execucao)
Fora do protocolo registrado. Pergunta: as conclusoes dependem da floresta aleatoria?
Modelo: HistGradientBoostingClassifier do scikit-learn, class_weight balanced, sem parada antecipada, demais parametros no padrao. Numero de iteracoes, 100 ou 300, escolhido na validacao para cada configuracao, com todas as contas conhecidas, como na floresta.
Caso base, sementes 101 a 110, mesmos atributos, mesmas observacoes de treino e teste, nas duas divisoes (original e corrigida).
Comparacoes: D-C, D-Dr, S7-C, S7-Dr e ganho ate 6 h menos apos 24 h; com 50 contas, E-C e E-Er. Tambem o nivel do modelo contra a floresta em C e D.
Intervalos de 95% pela mesma reamostragem. Todos os resultados serao relatados.
