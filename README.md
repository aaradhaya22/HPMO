# HPMO

**Machine Learning-Driven Adaptive Memory Allocation Framework for High-Performance Computing Systems**

HPMO is a research project exploring whether machine learning can improve memory allocation for HPC jobs compared with traditional allocation heuristics.

## Current Approach

- Historical HPC workload data
- ML-based memory usage prediction
- Pluggable memory allocation policies
- Algorithm-agnostic HPC workload simulator
- Standardized evaluation and comparison

The simulator allows different allocation strategies to be evaluated on the **same workload and conditions** without modifying the simulation core.

## Current Status

- Synthetic HPC workload generation
- Synthetic prediction pipeline for development
- User-request memory allocation baseline
- Modular simulation and evaluation framework

> **Note:** The current dataset and predictions are synthetic and are used only for development and testing. Real HPC workload data and trained ML models will be integrated in later experiments.

## Tech Stack

Python • Pandas • NumPy • Scikit-learn • LightGBM • Matplotlib

## Research Goal

To experimentally evaluate whether an ML-powered adaptive memory allocation strategy can reduce memory wastage while maintaining reliable job execution compared with baseline allocation strategies.

## Project Status

🚧 **Work in Progress**