# Roteiro de entrega - Grupo 5

Este documento converte os critérios de `Entregáveis-Avaliacao.pdf` em um
checklist reproduzível para o Robô Coletor.

## Estado atual

- [x] Ambiente Gymnasium próprio.
- [x] Sete ações discretas.
- [x] Bateria, recarga, obstáculos e múltiplos alvos.
- [x] Cenários `fixed`, `random_targets` e `random_all`.
- [x] Seeds reproduzíveis e seeds de avaliação não vistas.
- [x] Baseline aleatória, gulosa simples e heurística energética.
- [x] Scripts de DQN e PPO para cinco seeds.
- [x] Métricas agregadas, por seed e por episódio.
- [x] Curvas de aprendizado e demonstração PyGame.
- [x] Testes automatizados.
- [x] Retreinar DQN/PPO após a mudança da observação para 78 elementos.
- [x] Executar avaliação final dos três cenários.
- [x] Selecionar e analisar três sucessos e três falhas.
- [ ] Preencher relatório e slides com os resultados finais.

Os 30 modelos finais usam a versão de ambiente `2.2`, cinco seeds e 75 mil
passos. Modelos de versões anteriores são rejeitados automaticamente.

## Experimento final

Execute na raiz do projeto:

```powershell
python src/train.py --scenario fixed --timesteps 75000
python src/train.py --scenario random_targets --timesteps 75000
python src/train.py --scenario random_all --timesteps 75000

python src/evaluate.py --scenario fixed --episodes 100 --timesteps 75000
python src/evaluate.py --scenario random_targets --episodes 100 --timesteps 75000
python src/evaluate.py --scenario random_all --episodes 100 --timesteps 75000
```

Se as curvas ainda estiverem subindo no fim, repita o treino com um orçamento
maior e passe o mesmo valor a `--timesteps` na avaliação.

## Artefatos esperados por cenário

```text
models/<scenario>/<algorithm>_seed_<seed>.zip
results/<scenario>/training_times.csv
results/<scenario>/comparative_results.csv
results/<scenario>/per_seed_results.csv
results/<scenario>/episode_results.csv
results/<scenario>/representative_episodes.csv
results/<scenario>/learning_curves.png
```

`representative_episodes.csv` seleciona até três sucessos e três falhas de cada
agente/seed. Quando um agente não tiver três ocorrências de um resultado, use
`episode_results.csv` para aumentar o conjunto de avaliação ou relate que a
taxa observada foi zero.

## Estrutura do relatório

1. Descrição do problema.
2. Justificativa para Aprendizagem por Reforço.
3. Estado, ações, recompensa, episódio e critérios de término.
4. Implementação do ambiente Gymnasium.
5. DQN e PPO, incluindo hiperparâmetros.
6. Baselines aleatória, gulosa e energética.
7. Protocolo: cinco seeds de treino e seeds não vistas de avaliação.
8. Resultados quantitativos e curvas.
9. Análise de três sucessos e três falhas.
10. Discussão de recompensa, estabilidade e generalização.
11. Limitações e melhorias futuras.
12. Referências.
13. Declaração de uso de IA generativa.

### Decisões que precisam ser explicadas

- O sucesso exige coletar tudo e retornar com segurança à estação.
- A observação inclui o mapa completo para dar a DQN, PPO e baselines a mesma
  informação.
- O shaping usa `gamma * Phi(s') - Phi(s)` e distância BFS.
- `require_recharge=True` rejeita missões solucionáveis em uma única carga.

### Declaração de IA - modelo para revisão do grupo

> O grupo utilizou IA generativa como apoio na revisão da modelagem, na
> organização do código, na elaboração de testes e na discussão do protocolo
> experimental. Todo código gerado foi revisado pelos integrantes e validado
> com testes automatizados, execuções das baselines e treinos de verificação.
> Os resultados finais foram obtidos executando os scripts versionados e foram
> interpretados criticamente pelo grupo.

## Estrutura sugerida para 20 minutos

1. Problema e motivação - 2 min.
2. Modelagem do ambiente - 4 min.
3. Agentes e baselines - 3 min.
4. Protocolo experimental - 2 min.
5. Resultados e generalização - 4 min.
6. Demonstração gráfica - 3 min.
7. Falhas, limitações e conclusão - 2 min.

Comandos de demonstração:

```powershell
python src/visualize.py --agent nearest --scenario fixed --seed 10000
python src/visualize.py --agent heuristic --scenario random_all --seed 10000
python src/visualize.py --agent ppo --scenario random_all --model-seed 2026 --seed 10000
```

Durante a arguição, todos devem conseguir explicar a observação de 78 valores,
as sete ações, cada parcela da recompensa, as diferenças entre DQN/PPO e por que
a baseline gulosa falha mesmo quando coleta os três objetos.

Consulte `docs/RESULTADOS.md` para a tabela final e a análise crítica pronta
para adaptação ao relatório e aos slides.
