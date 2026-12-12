
# Deformable 3D Animal Shape Matching

## Overview

This project is developed as part of the Hot Topics in
Computer Vision course at Technische Universität Berlin
(Winter Semester 2026/2027).

The project investigates deformable 3D shape matching
for animals observed through multi-view video, focusing
on establishing geometric correspondences between a
reference 3D model and observed animal geometry under
non-rigid deformation, pose variation, and partial visibility.

## Objectives

- Investigate existing approaches for deformable 3D shape
  matching.
- Establish correspondences between reference animal meshes
  and observed geometry.
- Implement and evaluate a baseline matching approach.
- Explore advanced correspondence methods, including
  functional maps.
- Evaluate matching accuracy and robustness under different
  observation conditions.

## Proposed Workflow

1. Literature review and method selection.
2. Dataset exploration and preprocessing.
3. Reference mesh and observed geometry preparation.
4. Baseline shape matching.
5. Exploration of non-rigid correspondence methods.
6. Evaluation and visualization of results.

## Evaluation

The proposed evaluation will begin with controlled
experiments using synthetic or animated animal meshes,
followed, where feasible, by real multi-view video data.

Matching quality, robustness to deformation, and sensitivity
to partial observations will be investigated.

## Repository Structure

- `data/` — Dataset information and access instructions.
- `notebooks/` — Exploratory analysis and experiments.
- `src/` — Core implementation.
- `scripts/` — Pipeline execution scripts.
- `tests/` — Implementation tests.
- `results/` — Evaluation results and visualizations.
- `docs/` — Methodology and project documentation.

## Dataset

The project uses animal 3D models and multi-view video
data provided through the course resources.

Original datasets are not included in this repository.

## Team

- Caroline Dalmazzo
- Mustafa
- Cindy

## Project Status

Work in progress — research, feasibility analysis, and
methodological development.

## Installation

### Requirements
- Python 3.11
- Git

### 1. Clone the repository

git clone https://github.com/USERNAME/mouse-shape-matching.git

cd mouse-shape-matching

### 2. Create a virtual environment

python -m venv .venv

### 3. Activate the environment

Windows (PowerShell):

.venv\Scripts\Activate.ps1

Linux/macOS:

source .venv/bin/activate

### 4. Install dependencies

python -m pip install --upgrade pip

pip install -r requirements.txt