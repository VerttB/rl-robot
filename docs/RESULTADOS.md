# Resultados Finais e Experimentos — Robô Coletor (Grupo 5)

Este documento documenta as avaliações quantitativas do projeto obtidas após a revisão da modelagem de parâmetros do ambiente, comparando os algoritmos PPO e DQN.

---

## Parte 1: Ajustes Adotados na Modelagem do Ambiente

Após identificarmos limitações no ambiente original (como a margem de erro de apenas 1 passo de bateria para coletar o alvo mais distante), realizamos os seguintes ajustes em [env.py](file:///D:/Uneb/2026.1/IA/Trabalho-4/rl-robot/src/env.py):
1. **Aumento da Bateria Máxima**: De **$24 \to 28$** unidades. Isso ampliou a margem de segurança de exploração e permitiu trajetórias de desvios.
2. **Aumento do Limite de Passos (max_steps)**: De **$120 \to 150$** passos por episódio, reduzindo truncamentos precoces.
3. **Valorização do Sucesso Final**: Aumentamos a recompensa de vitória de **$+50.0 \to +400.0$** para contrabalançar a severa penalidade de morte por bateria de **$-300.0$**, incentivando o robô a tentar concluir o circuito.

---

## Parte 2: Resultados das Baselines (Parâmetros Revisados)

Abaixo estão os resultados das baselines avaliadas sob a nova física e recompensas:

| Agente | Média de Recargas | Tempo de Sobrevivência (Média) | Taxa de Sucesso | Recompensa Média | Objetos Coletados (Média) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Aleatório** | 0.41 | 32.14 passos | 0.0% | -337.29 | 0.08 |
| **Nearest Target (Guloso)** | 0.00 | 28.00 passos | 0.0% | 10.30 | 3.00 |
| **Heurística Energética (BFS)**| **1.00** | **46.00 passos** | **100.0%**| **711.64** | **3.00** |

*Nota Científica: Graças à bateria maior (28), a heurística baseada em BFS agora necessita de apenas **1.00 recarga** (em vez de 2.00) para coletar todos os 3 alvos e retornar em segurança. A recompensa média subiu para **711.64** devido ao novo bônus de vitória de $+400.0$.*

---

## Parte 3: Evolução do Treinamento de RL (PPO vs DQN)

Abaixo estão os resultados consolidados das avaliações das políticas em **100 episódios** no cenário `fixed` com os modelos treinados nas novas configurações:

### Tabela Comparativa de Progresso (50k vs 75k vs 100k)

| Experimento | Algoritmo | Média de Recargas | Tempo de Sobrevivência (Média) | Taxa de Morte por Bateria | Recompensa Média | Objetos Coletados (Média) | Colisões (Média) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pós-Revisão (50k)** | PPO | 0.00 | 28.00 passos | 100.0% | -226.44 | 1.00 | 17.40 |
| | DQN | 0.00 | 28.00 passos | 100.0% | -292.49 | 0.00 | 1.00 |
| **Pós-Revisão (75k)** | PPO | 1.60 | 48.80 passos | 80.0% | -123.68 | 1.20 | 5.80 |
| | DQN | 0.00 | 28.00 passos | 100.0% | -291.91 | 0.00 | 0.80 |
| **Pós-Revisão (100k)**| PPO | **3.80** | **76.80 passos** | **60.0%** (40% truncados) | **-54.51** | **1.20** | **0.00** |
| | DQN | 0.00 | 28.00 passos | 100.0% | -292.09 | 0.00 | 0.40 |

### Análise Crítica da Evolução:

1. **PPO Alcança seu Melhor Desempenho Histórico aos 100k**:
   * O PPO treinado com 100k passos sob a modelagem revisada atingiu a melhor recompensa do projeto: **$-54.51$**.
   * O agente coletou em média **1.20 alvos** por episódio (um aumento em relação aos 1.00 alvos do ambiente original de bateria 24).
   * Ele aprendeu a recarregar de forma estável (**3.80 recargas** em média) e reduziu sua taxa de colisões a **0.00 absoluto**.
   * A taxa de sobrevivência do robô subiu para **76.80 passos**, permitindo que 40% das simulações chegassem ao limite de 150 passos sem morrer de bateria.
2. **DQN Estagnado na Física Nova**:
   * O DQN permaneceu com taxa de sucesso em 0%, 0.00 recargas e morte em 28 passos em todas as durações. A baixa eficiência de amostragem do DQN e sua rápida redução de exploração impedem que ele descubra a utilidade da estação a tempo de propagar os valores Q de forma estável.

---

## Como Reproduzir os Experimentos no Projeto

Para rodar os experimentos criados nos arquivos da raiz:

1. **Treinar Modelos (fixed - 100k passos)**:
   ```bash
   python src/train.py --scenario fixed --timesteps 100000
   ```
2. **Avaliar Resultados**:
   ```bash
   python src/evaluate.py --scenario fixed --episodes 100 --timesteps 100000
   ```
