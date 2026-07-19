# Resultados finais - ambiente 2.2

Protocolo: cinco seeds de treinamento (`42`, `100`, `2026`, `777`, `999`), 75
mil passos por modelo e 100 seeds de avaliação não vistas (`10000` a `10099`).
Cada linha de PPO/DQN agrega 500 episódios, enquanto cada baseline usa 100.

## Taxa de sucesso

| Agente | Fixed | Alvos aleatórios | Tudo aleatório |
|---|---:|---:|---:|
| Aleatório | 0% | 0% | 0% |
| Objeto mais próximo | 0% | 1% | 1% |
| Heurística energética | 100% | 100% | 100% |
| PPO | 0% | 0% | 0% |
| DQN | 0% | 0% | 0% |

## Recompensa média e desvio-padrão

| Agente | Fixed | Alvos aleatórios | Tudo aleatório |
|---|---:|---:|---:|
| Aleatório | -331,32 ± 26,34 | -313,94 ± 44,72 | -325,31 ± 33,70 |
| Objeto mais próximo | 15,12 ± 0,00 | 17,27 ± 36,37 | 11,50 ± 40,22 |
| Heurística energética | 363,04 ± 0,00 | 363,08 ± 8,25 | 360,57 ± 5,19 |
| PPO | 26,05 ± 83,29 | -66,13 ± 100,13 | -243,92 ± 106,56 |
| DQN | -264,58 ± 43,61 | -298,92 ± 10,99 | -301,43 ± 8,84 |

## Comportamento observado

### Baselines

A baseline aleatória esgota a bateria em 100% dos episódios e quase nunca
coleta um objeto. A baseline do alvo mais próximo normalmente coleta os três
objetos, mas esgota a bateria antes de retornar à estação: sua média de objetos
é `3,00`, `2,99` e `2,96`, apesar da taxa de sucesso entre 0% e 1%. Isso demonstra
que navegação gulosa não resolve o gerenciamento de recurso.

A heurística energética alcança 100% de sucesso, zero colisões e nenhuma falha
de bateria. Ela realiza em média 2,00, 1,26 e 1,07 recargas nos três cenários.
Esse resultado confirma que todos os mapas são solucionáveis e que uma política
com planejamento explícito consegue completar a missão.

### PPO

PPO apresenta aprendizado nas curvas, especialmente no cenário fixo. A curva
média sobe de aproximadamente -330 para perto de -90, mas a faixa entre seeds
aumenta no fim. Nos mapas aleatórios, a melhora começa tarde e permanece
instável. Na avaliação determinística final nenhuma seed concluiu a missão.

No mapa fixo, PPO coleta em média um objeto, recarrega sete vezes e termina 80%
dos episódios por limite de passos. Em `random_targets`, não coleta objetos e
trunca 90,4% dos episódios. Em `random_all`, 70,6% terminam por bateria e 29,4%
por limite. O desempenho piora com a variabilidade do mapa, evidenciando baixa
generalização.

### DQN

DQN permanece próximo de -300 durante quase todo o treinamento. Na avaliação,
falha por bateria em 100% dos episódios dos cenários aleatórios e coleta em
média zero objetos. No cenário fixo coleta 0,4 objeto por episódio, mas também
falha por bateria em 100% dos casos.

O comportamento é compatível com um ciclo de ações pouco informativo e mostra
que a exploração e a representação MLP atuais não foram suficientes para
aprender planejamento de longo horizonte em 75 mil passos.

## Estabilidade e generalização

PPO supera DQN em recompensa e mostra tendência de melhora, porém possui grande
variância entre seeds. DQN é mais estável numericamente, mas estável em uma
política ruim. A distância entre a heurística e os agentes treinados cresce nos
cenários aleatórios, indicando que a generalização completa ainda não foi
aprendida.

Um piloto adicional de 300 mil passos em uma seed do cenário fixo também não
produziu sucesso, mostrando que apenas aumentar o orçamento não garante resolver
o problema com os hiperparâmetros atuais.

## Análise de sucessos e falhas

Os arquivos `representative_episodes.csv` contêm até três sucessos e três falhas
por agente/seed. Os sucessos disponíveis vêm da heurística energética e, nos
cenários aleatórios, de casos raros da baseline gulosa. PPO e DQN fornecem
diversos episódios de falha para análise de trajetória.

Para a apresentação, recomenda-se mostrar:

1. três sucessos da heurística, destacando retorno e recarga;
2. uma falha gulosa após coletar os três objetos;
3. uma falha PPO por limite de passos;
4. uma falha DQN por bateria.

## Limitações e melhorias futuras

- Treinar PPO com normalização de recompensa e busca de hiperparâmetros.
- Aumentar a rede ou usar uma representação espacial/CNN para o mapa.
- Testar curriculum: um alvo, depois múltiplos alvos e recarga obrigatória.
- Adicionar avaliação periódica e salvar o melhor modelo, não apenas o último.
- Ajustar exploração do DQN e testar replay maior/priorizado.
- Comparar shaping atual com recompensa sem potencial.
- Avaliar orçamentos maiores somente após corrigir estabilidade e exploração.

Os resultados negativos devem ser apresentados como achado experimental, não
como sucesso dos agentes: o pipeline é reproduzível, o ambiente é solucionável
e a análise explica concretamente por que as políticas aprendidas falham.
