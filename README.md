# Robô Coletor com Bateria, Recarga e Alvos Dinâmicos

Ambiente próprio de Aprendizagem por Reforço desenvolvido pelo Grupo 5 para a
disciplina de Inteligência Artificial (2026.1).

O robô deve coletar múltiplos objetos, contornar obstáculos, administrar a
bateria e retornar à estação para recarregar. O projeto inclui baseline
heurística, Q-learning tabular, DQN e PPO.

## Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Testes

```bash
python -m pytest -q
```

A suíte cobre API Gymnasium, ações, eventos de `info`, reprodução por seed,
diversidade entre seeds, ausência de sobreposição, conectividade, viabilidade
energética, necessidade de recarga e execução da baseline nos três cenários.

## Cenários oficiais

| Nome | Alvos | Obstáculos | Uso recomendado |
|---|---|---|---|
| `fixed` | Fixos | Fixos | Controle e depuração |
| `random_targets` | Sorteados | Fixos | Generalização de objetivos |
| `random_all` | Sorteados | Sorteados | Generalização completa |

O cenário é selecionado no construtor:

```python
from env import RobotCollectorEnv

env = RobotCollectorEnv(scenario="random_all")
obs, info = env.reset(seed=2026)
```

O ambiente também é registrado como `RobotCollector-v0` e pode ser criado com
`gymnasium.make`.

A mesma seed reproduz o mesmo mapa. Seeds diferentes geram mapas diferentes
nos cenários aleatórios.

## Geração e validade dos mapas

Mapas aleatórios usam exclusivamente `self.np_random`, inicializado por
`reset(seed=...)`. Um mapa somente é aceito quando:

- estação, objetos e obstáculos não se sobrepõem;
- todos os objetos são alcançáveis a partir da estação;
- cada objeto pode ser visitado e seguido de retorno à estação com uma carga;
- com `require_recharge=True`, a missão completa não cabe em uma única carga.

Caso não seja possível criar um mapa após `generation_attempts`, o ambiente
gera uma exceção clara, sugerindo reduzir obstáculos ou aumentar a bateria.

## Configuração do ambiente

```python
RobotCollectorEnv(
    grid_size=8,
    max_battery=24,
    num_targets=3,
    num_obstacles=8,
    scenario="fixed",
    randomize_targets=None,
    randomize_obstacles=None,
    max_steps=120,
    generation_attempts=200,
    require_recharge=True,
    reward_gamma=0.99,
    render_mode=None,
)
```

- `scenario` define uma das três configurações oficiais.
- As opções `randomize_*` podem sobrescrever individualmente o cenário.
- `require_recharge=True` rejeita mapas de dois ou mais alvos cuja rota mínima
  completa caiba em uma única carga.
- A bateria padrão 24 permite visitar cada alvo separadamente, mas exige
  recargas durante a missão completa.

## Observação

A observação normalizada contém:

- posição do robô;
- bateria;
- posição da estação;
- posição e estado ativo de cada objeto;
- mapa completo de obstáculos, achatado em ordem de linhas.

Seu tamanho é `5 + 3 * num_targets + grid_size**2` — 78 elementos na
configuração padrão. Assim, DQN, PPO e baselines recebem a mesma informação
global sobre o mapa.

## Ações

| Índice | Ação |
|---:|---|
| 0 | Cima |
| 1 | Baixo |
| 2 | Esquerda |
| 3 | Direita |
| 4 | Coletar |
| 5 | Recarregar |
| 6 | Esperar |

Coleta e recarga são explícitas. Recarregar só funciona na estação e pode ser
feito com a última unidade de energia. Uma recarga válida não consome energia;
as demais ações consomem uma unidade. Tentar recarregar com a bateria já cheia
é inválido, recebe penalidade e consome energia.

## Recompensa implementada

| Evento | Recompensa |
|---|---:|
| Custo básico da ação | -0,2 |
| Colisão | -2 adicionais |
| Coleta válida | +100 |
| Coleta inválida | -5 adicionais |
| Recarga válida | restaura bateria, sem bônus |
| Recarga inválida | -5 adicionais |
| Esperar | -0,5 adicional |
| Bateria esgotada | -300 |
| Coletar tudo e retornar à estação | +50 |

Também é aplicado shaping potencial `gamma * Phi(s') - Phi(s)`, baseado na
menor distância BFS até os objetos e a estação. Ao contrário de Manhattan, essa
distância considera os obstáculos e preserva a política ótima sob o desconto
configurado.

Quando a bateria se aproxima da distância de retorno acrescida de uma margem
de quatro ações, o potencial passa a apontar exclusivamente para a estação.

## Finalização

- Sucesso: todos os objetos coletados e retorno à estação.
- Falha: bateria zerada.
- Truncamento: limite de passos alcançado.

O retorno final é uma extensão deliberada do enunciado: a missão só é segura
quando o robô entrega os objetos e retorna à base. Isso mantém o planejamento de
bateria relevante depois da última coleta.

O dicionário `info` contém:

```text
is_success
active_targets
objects_collected
collision
battery_depleted
recharged
scenario
```

## Baselines

A avaliação inclui três referências:

- aleatória;
- gulosa simples, que sempre persegue o objeto alcançável mais próximo;
- heurística energética.

A heurística energética usa BFS para calcular caminhos reais. Um objeto só é
escolhido se a bateria cobrir:

```text
robô -> objeto + COLLECT + objeto -> estação + margem
```

Se nenhum objeto for seguro, o robô retorna à estação. Nos cenários padrão, a
missão exige ao menos uma recarga.

```bash
python src/baseline.py
```

## Treinamento

Treinar DQN e PPO em cinco seeds:

```bash
python src/train.py --scenario fixed --timesteps 75000
python src/train.py --scenario random_targets --timesteps 75000
python src/train.py --scenario random_all --timesteps 75000
```

Modelos e logs são separados por cenário:

```text
models/<scenario>/
results/<scenario>/
```

O tempo de cada treinamento é persistido em
`results/<scenario>/training_times.csv`.

## Avaliação

```bash
python src/evaluate.py --scenario fixed --episodes 100
python src/evaluate.py --scenario random_targets --episodes 100
python src/evaluate.py --scenario random_all --episodes 100
```

A avaliação usa seeds a partir de `10000`, separadas das cinco seeds de
treinamento, e mede:

- recompensa média e desvio-padrão;
- taxa de sucesso;
- passos;
- colisões;
- recargas;
- bateria final e objetos coletados;
- falhas por bateria e por limite de passos;
- taxa de colisão por passo;
- tempo médio de treinamento, quando disponível.

São produzidos:

```text
comparative_results.csv
per_seed_results.csv
episode_results.csv
representative_episodes.csv
learning_curves.png
```

A baseline aleatória também recebe seed explícita. As curvas terminam no
orçamento real de treinamento e não extrapolam valores além do último log.

## Demonstração gráfica

```bash
python src/visualize.py --agent heuristic --scenario random_all --seed 2026
python src/visualize.py --agent nearest --scenario fixed --seed 2026
python src/visualize.py --agent ppo --scenario fixed --model-seed 2026
python src/visualize.py --agent dqn --scenario fixed --model-seed 2026
```

A janela PyGame mostra robô, alvos, carregador, obstáculos, bateria e passos.
Use `--text` para executar a mesma demonstração no terminal.

## Estrutura

- `src/env.py`: ambiente e geração de mapas.
- `src/baseline.py`: baseline energética com BFS.
- `src/q_learning.py`: Q-learning tabular.
- `src/train.py`: DQN/PPO por cenário e seed.
- `src/evaluate.py`: avaliação em seeds não vistas e curvas.
- `src/visualize.py`: demonstração gráfica ou textual.
- `tests/`: testes automatizados.
- `docs/ENTREGA.md`: checklist, protocolo, relatório e apresentação.
