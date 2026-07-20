# Guia de Interface de Linha de Comando (CLI) — Robô Coletor

Este documento descreve detalhadamente todos os scripts de linha de comando disponíveis no projeto, seus parâmetros, valores padrão e exemplos práticos de uso para execução e defesa do projeto.

---

## 1. Treinamento de Agentes (`src/train.py`)

Este script treina os modelos de PPO e DQN utilizando a biblioteca Stable-Baselines3.

```bash
python src/train.py [opções]
```

### Parâmetros Disponíveis:

| Argumento | Tipo | Opções | Padrão | Descrição |
| :--- | :---: | :---: | :---: | :--- |
| `--scenario` | string | `fixed`, `random_targets`, `random_all` | `random_all` | Cenário do ambiente onde o agente será treinado. |
| `--timesteps` | int | Qualquer inteiro positivo | `75000` | Orçamento total de passos de simulação por semente/algoritmo. |
| `--algorithms` | lista | `ppo`, `dqn` | `ppo dqn` | Algoritmos de RL que serão treinados em fila. |
| `--seeds` | lista | Inteiros separados por espaço | `42 100 2026 777 999` | Lista de sementes usadas para inicializar o ambiente e os modelos. |

### Exemplos Práticos:

* **Treinar apenas o PPO no cenário fixo com 100k passos**:
  ```bash
  python src/train.py --scenario fixed --algorithms ppo --timesteps 100000
  ```
* **Treinar DQN e PPO com apenas duas sementes rápidas**:
  ```bash
  python src/train.py --scenario random_targets --seeds 42 2026 --timesteps 50000
  ```

---

## 2. Avaliação de Agentes (`src/evaluate.py`)

Este script avalia o desempenho final dos agentes (aleatório, baselines e modelos de RL salvos) em sementes não vistas durante o treino. Ele gera arquivos CSV com estatísticas agregadas por episódio e gera as curvas de aprendizado em imagem.

```bash
python src/evaluate.py [opções]
```

### Parâmetros Disponíveis:

| Argumento | Tipo | Opções | Padrão | Descrição |
| :--- | :---: | :---: | :---: | :--- |
| `--scenario` | string | `fixed`, `random_targets`, `random_all` | `random_all` | Cenário a ser avaliado. |
| `--episodes` | int | Qualquer inteiro positivo | `100` | Número de episódios de avaliação (sementes não vistas). |
| `--timesteps` | int | Qualquer inteiro positivo | `75000` | Filtro para buscar metadados de modelos correspondentes ao orçamento do treino. |

### Exemplos Práticos:

* **Avaliar os modelos treinados com 100k passos no cenário fixo rodando 100 episódios**:
  ```bash
  python src/evaluate.py --scenario fixed --episodes 100 --timesteps 100000
  ```

---

## 3. Visualização e Demonstração (`src/visualize.py`)

Este script inicializa uma simulação interativa e renderizada do ambiente para demonstração em sala.

```bash
python src/visualize.py [opções]
```

### Parâmetros Disponíveis:

| Argumento | Tipo | Opções | Padrão | Descrição |
| :--- | :---: | :---: | :---: | :--- |
| `--agent` | string | `random`, `nearest`, `heuristic`, `ppo`, `dqn` | `heuristic` | Agente/política que tomará as ações na demonstração. |
| `--scenario` | string | `fixed`, `random_targets`, `random_all` | `random_all` | Cenário do mapa a ser gerado para a simulação. |
| `--seed` | int | Qualquer inteiro | `2026` | Semente do mapa. Mesma semente gera o mesmo mapa. |
| `--model-seed` | int | `42`, `100`, `2026`, `777`, `999` | `2026` | Semente do modelo de RL treinado a ser carregado (apenas para PPO/DQN). |
| `--delay` | float | Segundos (ex: 0.1, 0.5) | `0.25` | Tempo de espera (em segundos) entre cada ação. |
| `--text` | flag | N/A (basta incluir) | Falso | Desativa a interface gráfica em PyGame e renderiza em matriz ANSI no terminal. |

### Exemplos Práticos:

* **Visualizar a heurística energética (BFS) resolvendo um mapa difícil com atraso de 0.5 segundos**:
  ```bash
  python src/visualize.py --agent heuristic --scenario random_all --seed 10005 --delay 0.5
  ```
* **Visualizar o PPO treinado com a semente 42 rodando em um mapa específico**:
  ```bash
  python src/visualize.py --agent ppo --scenario fixed --model-seed 42 --seed 10000
  ```
* **Executar no terminal (modo texto) sem abrir janela gráfica**:
  ```bash
  python src/visualize.py --agent nearest --scenario fixed --seed 10000 --text
  ```

---

## 4. Q-Learning Tabular (`src/q_learning.py`)

Este script treina e depois executa uma demonstração interativa de um agente de Q-Learning Tabular em modo texto no terminal.

```bash
python src/q_learning.py
```
*(Este script não possui parâmetros de linha de comando CLI adicionais, sendo executado de forma direta).*
