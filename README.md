# Flappy Bird AI

Small Python learning project where NEAT agents learn to play a simple Flappy Bird-style game.

The goal was to experiment with Pygame, basic simulation logic and neuroevolution.

## Features

- simple Flappy Bird clone in Pygame
- NEAT population training
- fitness-based learning loop
- CSV logging of training progress
- small plotting script for the training data

## Install

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python game.py
```

Training stats are written to:

```text
neat_training.csv
```

## Plot

```bash
python plot_training.py neat_training.csv
```

## Notes

This is a learning project, not a full game. It is based on the common Flappy Bird + NEAT idea and adjusted for my own practice.
