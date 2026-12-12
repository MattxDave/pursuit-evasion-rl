# PROJECT DOCKER DOCUMENTATION

**Program / Initiative:**  
**PI:**  
**Co-PI:**  
**Document Owner:**  
**Last Updated:** April 30, 2026

## Team Members
- Member 1
- Member 2
- Member 3
- Member 4
- Member 5
- Member 6
- Member 7
- Member 8

## Internal Use / Sharing Notice
This document is intended to serve as a shared master file for multiple project deliverables, Docker workflows, setup instructions, and team ownership notes. Each project should be documented in its own numbered section below. Add updates only to the relevant project section and keep commands aligned with the repository or container currently in use.

## Overview
This file collects multiple project environments into one shared document, similar to the example format you provided. Each project section should contain:

- a short project summary
- owners / points of contact
- what is included in that Docker or code package
- initial setup steps
- commands to run the project
- notes, issues, and recent updates

## Project Index
1. **Pursuit-Evasion RL** – multi-agent pursuit-evasion reinforcement learning environment, training workflows, simulation tools, and Docker packaging
2. **Project 2** – add title here
3. **Project 3** – add title here
4. **Project 4** – add title here

---

## 1. PURSUIT-EVASION RL
**Project Type:** Reinforcement learning environment and simulation package  
**Repository:** `pursuit-evasion-rl`  
**Primary Contacts:** Add names here

### Summary
This project contains reinforcement learning environments and simulators for single-agent and multi-agent pursuit-evasion experiments. The current focus is the multi-agent setting: guarded stations, coordinated pursuers, flocking evaders, self-play training, robust curriculum learning, simulation, validation, and Docker-based reproducibility.

### Included Components
- Core environment and agent logic in `src/`
- Single-agent training via `train.py`
- Multi-agent training via `train_multi.py`
- Robust curriculum training via `train_robust.py`
- Simulation and visualization via `simulate.py`, `simulate_multi.py`, `simulate_clean.py`, and `live_simulation.py`
- Utility scripts in `tools/`
- Validation script `test_logic.py`
- Docker packaging via `Dockerfile` and `docker-compose.yml`

### Repository Layout
```text
pur/
├── src/
│   ├── agents.py
│   ├── config.py
│   ├── debug_episode.py
│   ├── environment.py
│   ├── geometry.py
│   ├── multi_agents.py
│   ├── multi_config.py
│   ├── multi_environment.py
│   └── rewards.py
├── tools/
│   ├── check_multi_env.py
│   ├── setup_github.sh
│   ├── training_dashboard.py
│   └── visualize_multi_run.py
├── train.py
├── train_multi.py
├── train_robust.py
├── simulate.py
├── simulate_multi.py
├── simulate_clean.py
├── live_simulation.py
├── compare_hybrid_vs_classical.py
├── test_logic.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Initial Setup
#### Local Python Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### Docker Build
```bash
docker build -t pursuit-evasion-rl .
```

### Commands
#### 1. Training
**Single-agent training**
```bash
python train.py
```

**Multi-agent training**
```bash
python train_multi.py --mode alternating --timesteps 1000000 --n-envs 12
```

**Robust / curriculum training**
```bash
python train_robust.py --timesteps 1000000 --n-envs 8
```

#### 2. Simulation and Visualization
**Standard simulation**
```bash
python simulate.py
```

**Multi-agent simulation**
```bash
python simulate_multi.py --episodes 5 --no-render
```

**Clean fullscreen simulation**
```bash
python simulate_clean.py --fullscreen
```

**Simulation with trained models**
```bash
python simulate_clean.py --fullscreen \
  --pursuer-model models/<run>/final/pursuer_model.zip \
  --evader-model models/<run>/final/evader_model.zip
```

**Live simulation**
```bash
python live_simulation.py --both rl
```

**Visualization utilities**
```bash
python tools/visualize_multi_run.py --help
python tools/training_dashboard.py --help
```

#### 3. Validation
```bash
python test_logic.py
python tools/check_multi_env.py
```

#### 4. Docker Runtime Commands
**Run robust training**
```bash
docker run --rm \
  -v "$PWD/models:/app/models" \
  -v "$PWD/logs:/app/logs" \
  pursuit-evasion-rl \
  python train_robust.py --timesteps 1000000 --n-envs 8
```

**Run multi-agent training**
```bash
docker run --rm \
  -v "$PWD/models:/app/models" \
  -v "$PWD/logs:/app/logs" \
  pursuit-evasion-rl \
  python train_multi.py --mode alternating --timesteps 1000000 --n-envs 8
```

**Docker Compose**
```bash
docker compose up train-robust
docker compose run --rm test
docker compose run --rm dev
```

### Notes
- `train_multi.py` supports standard multi-agent self-play or side-specific workflows.
- `train_robust.py` adds curriculum learning and domain randomization.
- `logs/` and `models/` are runtime outputs and should usually be excluded from shareable copies.
- `test_logic.py` is the fastest sanity check before sharing or packaging.
- Docker GUI simulation requires additional host display setup; training and tests are the cleanest containerized workflows.

### Team Update Notes
- **Owner(s):**
- **Recent work completed:**
- **Files changed:**
- **Commands tested:**
- **Known issues:**
- **Next steps:**

---

## 2. PROJECT 2
**Project Type:**  
**Repository / Package:**  
**Primary Contacts:**

### Summary
Add a short summary of the project here.

### Included Components
- 
- 
- 

### Initial Setup
```bash
# Add setup commands here
```

### Commands
#### 1. Main Workflow
```bash
# Add main run commands here
```

#### 2. Validation / Testing
```bash
# Add test commands here
```

### Notes
- 
- 

### Team Update Notes
- **Owner(s):**
- **Recent work completed:**
- **Files changed:**
- **Commands tested:**
- **Known issues:**
- **Next steps:**

---

## 3. PROJECT 3
**Project Type:**  
**Repository / Package:**  
**Primary Contacts:**

### Summary
Add a short summary of the project here.

### Included Components
- 
- 
- 

### Initial Setup
```bash
# Add setup commands here
```

### Commands
#### 1. Main Workflow
```bash
# Add main run commands here
```

#### 2. Validation / Testing
```bash
# Add test commands here
```

### Notes
- 
- 

### Team Update Notes
- **Owner(s):**
- **Recent work completed:**
- **Files changed:**
- **Commands tested:**
- **Known issues:**
- **Next steps:**

---

## 4. PROJECT 4
**Project Type:**  
**Repository / Package:**  
**Primary Contacts:**

### Summary
Add a short summary of the project here.

### Included Components
- 
- 
- 

### Initial Setup
```bash
# Add setup commands here
```

### Commands
#### 1. Main Workflow
```bash
# Add main run commands here
```

#### 2. Validation / Testing
```bash
# Add test commands here
```

### Notes
- 
- 

### Team Update Notes
- **Owner(s):**
- **Recent work completed:**
- **Files changed:**
- **Commands tested:**
- **Known issues:**
- **Next steps:**

---

## Document Maintenance Instructions
- Keep each project in its own numbered section.
- Put shared team names at the top and project-specific owners inside each section.
- Keep commands copyable and tested before updating this file.
- Attach recent work, blockers, and ownership notes under the appropriate `Team Update Notes` block.
- Export this Markdown file to PDF only after all project sections have been reviewed.
