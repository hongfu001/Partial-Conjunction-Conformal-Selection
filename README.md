# Partial Conjunction Conformal Selection (PCCS)

This directory contains the simulation code for PCCS.
The command below reproduces the Table 1 experiment for the specified setting and writes the results for 500 random seeds.

## Setup

Run these commands from the `CODE` directory:

```bash
python -m pip install -r requirements.txt
```

## Reproduce Table 1

```bash
python main.py 1 500 1000 1000 1000 1 1 0 5 10 1 single 0.3 0.3 0.3
```
