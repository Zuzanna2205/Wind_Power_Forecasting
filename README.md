# Big Data Management (BDM) - Assignment 2: Wind Power Forecasting

This repository contains the solution for the second assignment of the Big Data Management (BDM) course. The primary goal of this project was to **train, evaluate, and deploy the best-performing model** for forecasting the wind power production in Orkney.

---

## Repository Structure

The repository is organized to separate the experimentation, data, and deployment assets:

* **`a2_materials`**
    * A copy of the starter repository materials provided for this assignment.
* **`deployment`**
    * Contains assets required for production setup, sample of data, and code for sending json file to virual machine with curl.
* **`model`**
    * This folder contains the code for the best-performing model identified during the experimentation phase, the raw datasets used as input for model training and evaluation, and logged model artifacts (e.g., `MLmodel`, `model.pkl`, `conda.yaml`).
* **`Assignment_2_Template_Experiments.py`**
    * The core experimentation file. This script was used to test and evaluate various machine learning models (e.g., XGBoost, Linear Regression) and hyperparameter combinations to determine the optimal solution.   
