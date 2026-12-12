# Pursuit-Evasion RL - GitHub Setup

This repository is already structured for sharing. Use this guide to publish a clean source-only copy to GitHub.

## Included in the Shareable Repo

- Source code in `src/`
- Training and simulation entry points in the repo root
- Utility scripts in `tools/`
- Docker files, `requirements.txt`, `README.md`, `LICENSE`, and CI config

## Excluded from Version Control

- `logs/`
- `models/`
- `.venv/`
- Python cache directories and temporary outputs

## Push to GitHub

### Option 1: Interactive Helper

```bash
cd /Users/Matthew/pur
./tools/setup_github.sh
```

### Option 2: Manual Setup

1. Create a new empty repository on GitHub at https://github.com/new
2. Do not initialize it with a README, license, or `.gitignore`
3. Run:

```bash
cd /Users/Matthew/pur
git remote add origin https://github.com/YOUR_USERNAME/pursuit-evasion-rl.git
git branch -M main
git push -u origin main
```

### Option 3: GitHub CLI

```bash
cd /Users/Matthew/pur
gh repo create pursuit-evasion-rl --public --source=. --remote=origin --push
```

## Quick Checks Before Pushing

```bash
git status
python test_logic.py
docker build -t pursuit-evasion-rl .
```

## Suggested Repository Topics

- `reinforcement-learning`
- `multi-agent-systems`
- `pursuit-evasion`
- `python`
- `stable-baselines3`
- `gymnasium`

## Troubleshooting

- **Push rejected**: confirm the remote repository is empty.
- **Authentication failed**: use a GitHub personal access token or SSH remote.
- **Large files warning**: make sure `git status` does not show `logs/` or `models/`.

## After Pushing

- Verify the README renders correctly.
- Check that GitHub Actions start successfully.
- Optionally add badges, sample media, or release assets later.

Run `./tools/setup_github.sh` if you want the guided flow.
