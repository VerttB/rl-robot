# Robô Coletor com Bateria, Recarga e Alvos Dinâmicos

Quarto trabalho prático da disciplina de Inteligência Artificial (2026.1).
Desenvolvido pelo **Grupo 5**.

## Estrutura do Projeto

O projeto está organizado da seguinte forma:
- `requirements.txt`: Dependências do projeto (Gymnasium, Stable-Baselines3, PyGame, etc.).
- `src/`: Código-fonte principal.
  - `env.py`: Implementação do ambiente Gymnasium (`RobotCollectorEnv`).
  - `baseline.py`: Agentes de baseline (Aleatório, Heurístico/Guloso).
  - `train.py`: Script para treinamento das políticas (DQN e PPO) sob diferentes sementes.
  - `evaluate.py`: Scripts de avaliação dos agentes, geração de gráficos e comparação experimental.
- `README.md`: Este arquivo com as especificações e instruções.

## Modelagem do Problema de Aprendizagem por Reforço

### 1. Espaço de Estados (Observation Space)
O estado do ambiente é representado por:
- Posição do robô $(x, y)$
- Nível da bateria (de $0$ a $MaxBattery$)
- Posições dos alvos/objetos dinâmicos
- Posição da estação de recarga
- Grid contendo obstáculos (fixos ou gerados dinamicamente)

### 2. Espaço de Ações (Action Space)
Ações discretas:
- 0: Mover para Cima (Up)
- 1: Mover para Baixo (Down)
- 2: Mover para a Esquerda (Left)
- 3: Mover para a Direita (Right)
- 4: Coletar Objeto (Collect)
- 5: Recarregar Bateria (Recharge)
- 6: Esperar (Wait)

### 3. Função de Recompensa (Reward Design)
- Coleta bem-sucedida de um objeto: $+100$
- Recarga bem-sucedida na estação: $+20$ (incentivar recarga quando bateria está baixa)
- Penalidade por movimento: $-1$ (para buscar eficiência de caminhos)
- Penalidade por colisão com obstáculo/tentativa de sair do grid: $-5$
- Penalidade por descarregar bateria completamente (bateria = 0): $-100$
- Coleta inválida (tentativa de coletar onde não há objeto): $-10$
- Recarga inválida (tentativa de recarregar fora da estação): $-10$

### 4. Condições de Término (Episode Termination/Truncation)
- Todos os objetos coletados (Sucesso)
- Bateria zerada (Fracasso)
- Limite de passos alcançado (Truncado)
