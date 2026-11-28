# H-DQN: Hierarchical Deep Reinforcement Learning for Autonomous Network Defense

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C?logo=pytorch&logoColor=white)
![Environment](https://img.shields.io/badge/Environment-CybORG%20%7C%20CAGE%20Challenge%201-informational)

A hierarchical DQN (H-DQN) for autonomous cyber defense, trained and evaluated in the **CAGE Challenge 1** environment (CybORG). A meta-agent learns to coordinate six specialized defensive agents against scripted attackers, and is compared to a monolithic DQN baseline and to the official challenge leaderboard.

This repository accompanies my master's thesis (*essai*) in Information Science and Technology at the Université du Québec en Outaouais (UQO).

🇫🇷 [Version française plus bas](#version-française)

---

## Overview

The CybORG blue team faces a large action space (54 actions) and partial observability. Instead of training a single agent over every action, H-DQN splits the decision in two levels:

- **Specialized agents** (low level): six DQN agents, each trained on one type of defensive action.
- **Meta-agent** (high level): a DQN that observes the network and selects which specialized agent acts at each step.

## Architecture

```mermaid
flowchart TD
    O["Observation (52 features)<br/>4 values x 13 hosts"] --> M["Meta-agent DQN"]
    M -->|selects| S1[Sleep]
    M -->|selects| S2[Monitor]
    M -->|selects| S3[Analyse]
    M -->|selects| S4[Remove]
    M -->|selects| S5[Restore]
    M -->|selects| S6[Misinform]
    S1 & S2 & S3 & S4 & S5 & S6 --> A["Primitive action in CybORG (54 actions)"]
```

| Agent | Actions | Role |
|---|---|---|
| Sleep | 1 | Do nothing (passive reference policy) |
| Monitor | 1 | Collect alerts across all 13 hosts |
| Analyse | 13 | Investigate a host for malicious code |
| Remove | 13 | Remove the attacker from a compromised host (ineffective once escalated) |
| Restore | 13 | Restore an escalated host (costs -1, last resort) |
| Misinform | 13 | Deploy a decoy on a host likely to be targeted |

The system is made of **seven independent DQN networks** (one meta-agent, six specialized agents). Only the meta-agent learns from the hierarchical transitions, and the specialized agents are frozen in pure exploitation mode (ε = 0) during Phase 2 to keep the environment stationary.

## Training

1. **Phase 1:** each specialized agent is trained independently on its own action subspace.
2. **Phase 2:** the meta-agent is trained to coordinate the frozen specialized agents.

Both phases are run against the two scripted attackers of the scenario (`scenario1b`, 13 hosts, 3 subnets): `B_lineAgent` and `RedMeanderAgent`.

| Hyperparameter | Specialized agents | Meta-agent |
|---|---|---|
| Episodes | 200 | 200 |
| Episode length | 100 steps | 100 steps |
| Learning rate | 1e-4 | 1e-4 |
| Discount γ | 0.99 | 0.99 |
| ε (start → end) | 1.0 → 0.05 | 1.0 → 0.05 |
| ε decay | 0.0001 | 0.00005 |
| Mini-batch size | 32 | 32 |
| Replay buffer | 5000 | 5000 |
| Target network update | every 1000 steps | every 1000 steps |

## Results

### Phase 1: specialized agents

Mean cumulative reward over 100 episodes of 100 steps (higher is better):

| Agent | vs B_lineAgent | vs RedMeanderAgent |
|---|---|---|
| Sleep | -1171.8 | -757.4 |
| Monitor | -1175.3 | -769.5 |
| Analyse | -1170.6 | -765.6 |
| Remove | -862.5 | -738.2 |
| Restore | -1074.6 | -477.9 |
| Misinform | **-109.1** | **-105.8** |

Misinform is the only specialized agent that learned an effective policy. Remove and Restore did not converge sufficiently in Phase 1.

### Phase 2: meta-agent

Cumulative score after 100 steps (100 episodes): **-70.99 ± 27.23** against B_lineAgent and **-69.26 ± 29.47** against RedMeanderAgent.

Distribution of the specialized agents selected by the meta-agent:

| Agent | vs B_lineAgent | vs RedMeanderAgent |
|---|---|---|
| Restore | 37.6% | 3.2% |
| Misinform | 33.6% | 38.9% |
| Remove | 17.4% | 7.1% |
| Analyse | 6.1% | 27.4% |
| Monitor | 4.4% | 13.6% |
| Sleep | 1.0% | 10.0% |

### Comparison with the CAGE Challenge 1 leaderboard

Total score following the official formula (sum over 30, 50 and 100 steps against B_line, Meander and Sleep; higher is better):

| Approach | Method | Total score |
|---|---|---|
| Mindrake (1st) | H-PPO + ICM | -30.07 |
| Raytheon (2nd) | H-PPO | -49.35 |
| CUABv2 (3rd) | DDQN + RNN | -119.01 |
| **My DQN** | DQN | **-187.17** |
| CUABv1 (4th) | DDQN | -213.76 |
| **My H-DQN** | H-DQN | **-226.31** |

> Leaderboard scores are validated on 1000 episodes. Mine are computed on 100 episodes and are given for reference only, so they are not directly comparable.

### Key findings

- The monolithic DQN baseline (-187.17) outperforms CUABv1 (-213.76), which validates the implementation.
- The H-DQN (-226.31) scores slightly below the monolithic DQN. This is explained by the insufficient Phase 1 convergence of Remove and Restore, which leads the meta-agent to a suboptimal strategy (for example, over-selecting Restore against B_lineAgent).
- The H-DQN beats the monolithic DQN at the shortest horizon (30 steps) against B_lineAgent (-14.64 vs -15.98), which suggests that the hierarchy helps on short horizons.
- H-PPO approaches perform better than H-DQN here, possibly because a stochastic policy copes better with partial observability.

### Future work

Better Phase 1 convergence for Remove and Restore, an intrinsic curiosity module (as in the winning approach), and a PPO-based hierarchy.

## Repository content

| File | Purpose |
|---|---|
| `train_dqn_universal.py` | Train a DQN agent (specialized agents and baseline) |
| `train_phase2_meta.py` | Phase 2: train the meta-agent |
| `evaluate_specialized_single.py` | Evaluate one specialized agent |
| `evaluate_meta_agent.py` | Evaluate the hierarchical meta-agent |
| `evaluate_dqn_by_steps_fixed.py` | Evaluate a DQN agent at different episode lengths |

## Getting started

**Requirements:** Linux, Python 3, PyTorch, and CybORG (CAGE Challenge 1).

```bash
# 1. Install CybORG (CAGE Challenge 1)
git clone https://github.com/cage-challenge/cage-challenge-1.git
cd cage-challenge-1/CybORG
pip install -e .

# 2. Install PyTorch, then copy the scripts of this repository into the CybORG folder
pip install torch
```

```bash
# Phase 1: specialized agents (and DQN baseline)
python train_dqn_universal.py

# Phase 2: meta-agent
python train_phase2_meta.py

# Evaluation
python evaluate_specialized_single.py
python evaluate_meta_agent.py
python evaluate_dqn_by_steps_fixed.py
```

Check the arguments and file paths at the top of each script before running them.

## References

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518.
- Kulkarni, T. D. et al. (2016). *Hierarchical Deep Reinforcement Learning: Integrating Temporal Abstraction and Intrinsic Motivation.* NeurIPS.
- TTCP CAGE Working Group (2021). *CybORG CAGE Challenge 1.*

## Author

**Sokhna Diarra Mbaye**, M.Sc. in Information Science and Technology (UQO)
Portfolio: [sokhna23.github.io](https://sokhna23.github.io) · GitHub: [@Sokhna23](https://github.com/Sokhna23) · sokhnadiarrambaye23@gmail.com

---

<a id="version-française"></a>

# Version française

## H-DQN : apprentissage par renforcement profond hiérarchique pour la défense réseau autonome

Architecture DQN hiérarchique (H-DQN) pour la cyberdéfense autonome, entraînée et évaluée dans l'environnement **CAGE Challenge 1** (CybORG). Un méta-agent apprend à coordonner six agents défensifs spécialisés face à des attaquants scriptés. Il est comparé à un DQN monolithique et au classement officiel du défi. Ce dépôt accompagne mon essai de maîtrise en Science et technologie de l'information à l'Université du Québec en Outaouais (UQO).

### Principe

Au lieu d'entraîner un seul agent sur les 54 actions, H-DQN sépare la décision en deux niveaux :

- **Agents spécialisés** (bas niveau) : Sleep, Monitor, Analyse, Remove, Restore et Misinform, six DQN entraînés chacun sur un type d'action défensive.
- **Méta-agent** (haut niveau) : un DQN qui observe le réseau (52 caractéristiques) et choisit quel agent spécialisé agit à chaque pas.

Le système compte sept réseaux DQN indépendants. Pendant la phase 2, les agents spécialisés sont figés (ε = 0) pour que l'environnement reste stationnaire pour le méta-agent.

### Entraînement

1. **Phase 1 :** entraînement indépendant de chaque agent spécialisé (200 épisodes de 100 pas).
2. **Phase 2 :** entraînement du méta-agent (200 épisodes de 100 pas).

Les deux phases utilisent les deux adversaires du scénario : `B_lineAgent` et `RedMeanderAgent`. Hyperparamètres principaux : taux d'apprentissage 1e-4, γ = 0,99, mini-lot de 32, tampon de 5000, réseau cible mis à jour tous les 1000 pas.

### Résultats

| Approche | Méthode | Score total |
|---|---|---|
| Mindrake (1er) | H-PPO + ICM | -30,07 |
| Raytheon (2e) | H-PPO | -49,35 |
| CUABv2 (3e) | DDQN + RNN | -119,01 |
| **Mon DQN** | DQN | **-187,17** |
| CUABv1 (4e) | DDQN | -213,76 |
| **Mon H-DQN** | H-DQN | **-226,31** |

Les scores du classement sont validés sur 1000 épisodes, les miens sur 100 épisodes : la comparaison est donnée à titre indicatif.

- Le DQN monolithique dépasse CUABv1, ce qui valide l'implémentation.
- Le H-DQN obtient un score un peu inférieur à celui du DQN monolithique, à cause de la convergence insuffisante de Remove et Restore en phase 1. Il le dépasse toutefois à l'horizon court de 30 pas contre B_lineAgent (-14,64 contre -15,98).
- Seul Misinform a appris une politique efficace en phase 1 (reward moyen d'environ -109 et -106 contre B_lineAgent et RedMeanderAgent).
- Les approches H-PPO font mieux, probablement parce qu'une politique stochastique gère mieux l'observabilité partielle.

Les tableaux détaillés (phase 1, utilisation des agents, scores par horizon) se trouvent dans la section *Results* ci-dessus.

### Utilisation

Prérequis : Linux, Python 3, PyTorch et CybORG. Les commandes sont celles de la section *Getting started* ci-dessus.

### Auteure

**Sokhna Diarra Mbaye**, maîtrise en Science et technologie de l'information (UQO)
Portfolio : [sokhna23.github.io](https://sokhna23.github.io) · GitHub : [@Sokhna23](https://github.com/Sokhna23)
