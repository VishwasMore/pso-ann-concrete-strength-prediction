<div align="center">

# PSO-Optimized Artificial Neural Network for Concrete Strength Prediction

**A from-scratch Particle Swarm Optimization (PSO) implementation used to optimize an Artificial Neural Network (ANN) for concrete compressive-strength regression.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-From--scratch%20ANN-013243?logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Data%20preparation%20%26%20metrics-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Optional%20training%20API-000000?logo=flask&logoColor=white)
![Status](https://img.shields.io/badge/Project-Research%20%26%20Experiments-blue)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Objectives](#project-objectives)
- [How It Works](#how-it-works)
- [Implementation Details](#implementation-details)
- [Dataset](#dataset)
- [Experiments](#experiments)
- [Recorded Results](#recorded-results)
- [Training Visualizations](#training-visualizations)
- [Browser GUI](#browser-gui)
- [Flask Training API](#flask-training-api)
- [Running the GUI](#running-the-gui)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Notebook](#running-the-notebook)
- [Running the Flask Server](#running-the-flask-server)
- [Limitations and Reproducibility Notes](#limitations-and-reproducibility-notes)
- [Possible Improvements](#possible-improvements)
- [References](#references)

## Overview

This project explores a gradient-free approach to training a neural network. A feed-forward Artificial Neural Network (ANN) is implemented from scratch with NumPy, and Particle Swarm Optimization (PSO) is used to search for its weights and biases. The combined PSO–ANN model is applied to a regression problem: predicting the compressive strength of concrete from eight input features.

Unlike conventional neural-network training with backpropagation and gradient-based optimizers, this implementation treats the ANN's complete parameter set as a candidate solution. Each particle in the swarm represents one possible set of network weights and biases. The particles move through the search space, using personal and informant experience to find parameter values that reduce the training Mean Absolute Error (MAE).

The notebook also investigates how network architecture and PSO settings affect predictive performance. An additional experiment extends the search space so PSO can evolve a hidden-layer activation choice as well as the ANN parameters.

> **Project interface:** The repository includes the Jupyter notebook, a Flask training API (`src/pso_ann_server.py`), and a browser-based GUI (`frontend/index.html`). The GUI lets a user configure PSO and ANN parameters, start optimization, monitor the convergence curve, and inspect final regression metrics and predictions.

## Project Objectives

1. Implement a configurable, fully connected ANN using NumPy.
2. Implement Particle Swarm Optimization with informants (PSO with Informants / Algorithm 39) from scratch.
3. Connect PSO to the ANN by encoding its weights and biases as a particle position vector.
4. Train the combined model to predict concrete compressive strength.
5. Experiment with ANN architecture, swarm-size/iteration allocation, and PSO coefficients.
6. Explore an extended PSO search space that includes activation-function selection.
7. Provide a Flask API that can start a training run and expose its progress and final evaluation results.
8. Build a browser-based interface for configuring experiments and visualizing optimization progress and predictions.

## How It Works

```mermaid
flowchart TD
    A[Concrete Compressive Strength Dataset] --> B[Load 8 input features and target]
    B --> C[Scale features and target]
    C --> D[Training and test split]
    D --> E[Build ANN architecture]
    E --> F[Flatten weights and biases into a vector]
    F --> G[Initialize PSO particles]
    G --> H[Assign particle vector to ANN parameters]
    H --> I[Forward pass on training data]
    I --> J[Calculate training MAE]
    J --> K[Update particle velocity and position]
    K --> L{Stopping criterion reached?}
    L -- No --> H
    L -- Yes --> M[Load best parameter vector]
    M --> N[Evaluate on held-out test set]
    N --> O[MAE, R² and prediction analysis]
```

### PSO–ANN training concept

- **Particle position:** a one-dimensional vector containing every ANN weight and bias.
- **Fitness function:** Mean Absolute Error on the training set. PSO minimizes this value.
- **Personal best:** the best parameter vector found by an individual particle.
- **Informant best:** the best-known position among a particle's randomly selected informants.
- **Velocity and position updates:** each particle is updated using inertia, cognitive influence, and social influence.
- **Final evaluation:** the best parameter vector is loaded into the ANN and evaluated on the held-out test set.

The implementation uses the following standard PSO update structure:

\[
 v_i(t+1)=w v_i(t)+c_1 r_1(p_i-x_i(t))+c_2 r_2(l_i-x_i(t))
\]

\[
 x_i(t+1)=x_i(t)+v_i(t+1)
\]

where \(w\) is the inertia weight, \(c_1\) and \(c_2\) are the cognitive and social coefficients, \(p_i\) is the particle's personal best, and \(l_i\) is the best position found among its selected informants.

## Implementation Details

### 1. Artificial Neural Network from scratch

The ANN is implemented with NumPy rather than a high-level neural-network framework. It supports:

- Configurable layer sizes and neuron counts.
- Feed-forward computation using matrix multiplication and bias addition.
- Logistic (sigmoid), ReLU, tanh, and linear activation functions.
- Flattening all weights and biases into a single vector.
- Restoring a parameter vector to the original weight and bias matrices.

The parameter-vector interface allows PSO to optimize the complete ANN without requiring gradient calculations.

### 2. Particle Swarm Optimization with informants

The PSO implementation includes:

- Random particle initialization within configured bounds.
- Particle positions and velocities.
- Personal-best tracking.
- Random informant selection for each particle.
- Inertia, cognitive, and social update components.
- Position clipping to keep particles within the search bounds.
- Fitness-history recording for convergence analysis.

The notebook first checks the optimizer against the Sphere function, a standard minimization test whose global minimum is zero.

### 3. PSO–ANN integration

The ANN's parameter vector defines the PSO search dimension. For each candidate vector, the ANN parameters are updated, a forward pass is performed on the training data, and MAE is returned as the particle's fitness. The best vector found by PSO is then used for test-set predictions.

### 4. Evaluation metrics

- **Mean Absolute Error (MAE):** average absolute prediction error. The notebook reports the error on the normalized target and also converts the final test MAE back to MPa.
- **R² (coefficient of determination):** measures how much variation in the target is explained by the predictions.

## Dataset

The notebook uses the **Concrete Compressive Strength** regression dataset. The recorded notebook run contains **1,030 rows**, with **eight input features** and one continuous target representing concrete compressive strength in MPa.

The notebook expects the CSV at:

```text
../data/concrete_data.csv
```

This path is relative to the notebook's working directory when it is run from the `notebooks` folder. The dataset was not included in the supplied files or in this repository package. Place the appropriately named CSV in the `data/` directory before running the notebook.

Expected CSV layout:

- Eight feature columns.
- One final target column containing compressive strength.
- A header row, as expected by `pandas.read_csv`.

The notebook uses a 70/30 train-test split with `random_state=42`. It applies `MinMaxScaler` to the input features and target.

## Experiments

The notebook is organized around the following experiments:

| Experiment | What is investigated | Main comparison |
|---|---|---|
| PSO validation | Optimizer behaviour on the Sphere function | Convergence toward the zero minimum |
| ANN–PSO coupling | Parameter-vector integration | PSO minimizes ANN training MAE |
| Concrete regression | End-to-end PSO-trained ANN | Prediction performance on the test set |
| Q1: ANN architecture | Network size and activation choices | 8–8–1, 8–10–1, and 8–12–1 architectures |
| Q2: PSO evaluation budget | Swarm size versus iteration count | 10×50, 25×20, and 50×10 configurations |
| Q3: PSO coefficients | Inertia and acceleration coefficients | Different \(w\), \(c_1\), and \(c_2\) combinations |
| Activation evolution | Joint search over weights and a hidden activation gene | ReLU, tanh, or linear hidden activation selection |

### Best configuration recorded in the final notebook run

**ANN architecture**

- Input layer: 8 features
- Hidden layer: 8 neurons with ReLU activation
- Output layer: 1 neuron with linear activation

**PSO configuration**

| Parameter | Value |
|---|---:|
| Swarm size | 10 |
| Iterations | 50 |
| Inertia weight (`w`) | 0.4 |
| Cognitive coefficient (`c1`) | 2.0 |
| Social coefficient (`c2`) | 1.0 |
| Informants per particle | 3 |
| Search bounds | [-1, 1] |

## Recorded Results

The following values are taken from the saved outputs and written conclusions in the supplied notebook. They are presented as recorded results and have not been independently rerun as part of preparing this repository.

### Final PSO–ANN evaluation

| Metric | Recorded result |
|---|---:|
| Training MAE (normalized target) | 0.1104 |
| Test MAE (normalized target) | 0.1125 |
| Test MAE (original scale) | 9.03 MPa |
| Training R² | 0.573 |
| Test R² | 0.555 |

### Hyperparameter investigation highlights

| Investigation | Best configuration recorded | Test MAE (normalized) | Test R² |
|---|---|---:|---:|
| ANN architecture (Q1) | 8–8–1, ReLU → Linear | 0.1399 | 0.255 |
| PSO evaluation budget (Q2) | Swarm 10, 50 iterations | 0.1124 | 0.517 |
| PSO coefficients (Q3) | `w=0.4`, `c1=2.0`, `c2=1.0` | 0.1226 | 0.426 |
| Final selected model | 8–8–1 with selected PSO settings | 0.1125 | 0.555 |

The Q1–Q3 experiments are separate runs, so their metrics are not expected to match the final model's later run exactly. PSO is stochastic, and its initialization and search trajectory can change between runs.

### Activation-function evolution

The extension added an activation-selection gene to the PSO vector. In the saved run, the evolved hidden activation was ReLU and the best training MAE was recorded as approximately **0.1434**. This extension did not outperform the selected fixed-architecture model in the notebook's reported comparison.

## Training Visualizations

The notebook includes saved visualizations and analysis for:

- PSO convergence on the Sphere benchmark.
- PSO fitness/MAE convergence during ANN training.
- Actual versus predicted concrete strength.
- Residual-error distribution.
- Convergence when PSO also evolves the hidden activation function.

These charts help show both the optimization trajectory and the model's prediction errors. The actual notebook is the source for the saved plots and accompanying interpretation.

## Browser GUI

The project includes a browser-based frontend at `frontend/index.html`. It provides a dark-themed dashboard for interacting with the Flask training API without manually submitting HTTP requests.

### GUI features

- **Training configuration:** set swarm size, iteration count, PSO coefficients (`w`, `c1`, `c2`), hidden-layer sizes, and activation functions.
- **Optimization control:** start a PSO–ANN training run from the browser.
- **Live status:** display the current training state and iteration progress.
- **Convergence visualization:** update a line chart of the best fitness (training MAE) over PSO iterations.
- **Final evaluation:** display test MAE and R² after training finishes.
- **Prediction visualization:** show actual-versus-predicted values in a scatter plot, alongside a reference line for perfect predictions.

The frontend uses HTML, JavaScript, Tailwind CSS via its CDN, and Chart.js via its CDN. It sends requests to the Flask API at `http://127.0.0.1:5000`; therefore, the frontend and backend are designed to run locally on the same computer unless the API URL is changed in the JavaScript.

## Flask Training API

The repository also includes `src/pso_ann_server.py`, a Flask backend that exposes the PSO–ANN training process through HTTP endpoints. It runs training in a background thread and stores the current status, iteration progress, best fitness, and final evaluation results in an in-memory state object.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/start-training` | Starts a training run using the supplied JSON configuration |
| `GET` | `/status` | Returns the current training state, progress history, and results |

Example JSON body for `POST /start-training`:

```json
{
  "hidden_layers": "8",
  "activations": "relu,linear",
  "swarm_size": 10,
  "iterations": 50,
  "w": 0.4,
  "c1": 2.0,
  "c2": 1.0,
  "n_informants": 3
}
```

The server's `GET /status` response includes fields such as `is_training`, `current_iter`, `total_iters`, `best_fitness`, `status`, `progress`, and `results` (including MAE, R², and true/predicted pairs).

> **Backend note:** The Flask service is the backend API used by the included browser GUI. It enables CORS and exposes the `/start-training` and `/status` endpoints.

The server looks for `concrete_data.csv` in its current working directory. If it cannot load that file, it falls back to a generated synthetic dataset for demonstration. The synthetic-data fallback is not the concrete dataset and should not be used to claim concrete-strength benchmark results.

## Running the GUI

The GUI requires the Flask backend to be running first.

### 1. Install dependencies

From the repository root:

```bash
pip install -r requirements.txt
```

### 2. Start the Flask backend

Open a terminal in the repository root and run:

```bash
python src/pso_ann_server.py
```

The API starts at `http://127.0.0.1:5000`. Keep this terminal open while using the interface.

The server currently looks for `concrete_data.csv` in its current working directory. Because the command above starts it from the repository root, put a copy of the dataset in the repository root for GUI/backend runs. The notebook separately expects `data/concrete_data.csv`. If the server cannot find its CSV, it uses synthetic demonstration data; the GUI displays the active data source so this can be distinguished from a real dataset run.

### 3. Serve the frontend

Open a second terminal and run:

```bash
cd frontend
python -m http.server 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 4. Run an experiment

1. Set the swarm size and iteration count.
2. Set the PSO coefficients (`w`, `c1`, `c2`).
3. Specify hidden-layer sizes and comma-separated activation functions (for example, `relu,linear`).
4. Select **Start Optimization**.
5. Monitor the convergence curve and status badge. When training finishes, review the MAE, R², data source, and actual-versus-predicted scatter plot.

The frontend loads Tailwind CSS and Chart.js from public CDNs, so an internet connection is needed for those libraries when opening the GUI.

## Repository Structure

```text
pso-ann-concrete-strength-prediction/
│
├── notebooks/
│   └── pso_ann_concrete_strength_prediction.ipynb
│
├── src/
│   └── pso_ann_server.py
│
├── frontend/
│   └── index.html
│
├── data/
│   └── README.md
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Python 3.9 or later is recommended.

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/pso-ann-concrete-strength-prediction.git
   cd pso-ann-concrete-strength-prediction
   ```

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv .venv
   ```

   Windows:

   ```bash
   .venv\Scripts\activate
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Add the dataset as `data/concrete_data.csv` for the notebook. The CSV is not included in this repository package.

## Running the Notebook

Launch Jupyter from the repository root:

```bash
jupyter notebook
```

Open:

```text
notebooks/pso_ann_concrete_strength_prediction.ipynb
```

Make sure the dataset is available at `data/concrete_data.csv`. Run the notebook cells in order. The notebook contains code, saved outputs, charts, written analysis, and the final experiment summary.

## Running the Flask Server

From the repository root, place a copy of the dataset at `concrete_data.csv` (the server's current code reads this filename from the current working directory), then run:

```bash
python src/pso_ann_server.py
```

The API starts on:

```text
http://127.0.0.1:5000
```

You can query the current state with:

```bash
curl http://127.0.0.1:5000/status
```

To start a run, send a JSON POST request to `/start-training` using the configuration format shown in the [Flask Training API](#flask-training-api) section. The server is intended for local experimentation; it is not configured as a production service.

## Limitations and Reproducibility Notes

- **Dataset not bundled:** the CSV must be obtained separately and placed in the expected location.
- **Frontend not included:** the supplied Flask file provides API routes but not the graphical frontend.
- **Stochastic optimization:** different PSO runs can produce different results. The metrics in this README are the notebook's recorded outputs.
- **Scaling procedure:** the notebook fits the MinMax scalers before the train-test split. For a stricter evaluation workflow, fit preprocessing objects on the training partition only and then transform the test partition.
- **Hyperparameter selection:** the notebook compares configurations using test-set metrics. A more rigorous experiment would use a validation set for selection and reserve the test set for the final one-time evaluation.
- **Model capacity and optimization:** the selected model's test R² of 0.555 indicates moderate predictive performance, with room for improvement.
- **Flask state:** the server uses a single in-memory global training state and is designed for a local demonstration rather than concurrent or production use.
- **Synthetic fallback:** if the server does not find `concrete_data.csv`, it generates synthetic data. Results from this fallback are only for demonstrating the API flow.

## Possible Improvements

- Add a dedicated GUI frontend and connect it to the Flask API.
- Use a validation split or cross-validation for hyperparameter selection.
- Fit scalers only on the training data to avoid information leakage.
- Compare PSO–ANN with gradient-trained ANN and established regression baselines.
- Add repeated-seed experiments and report mean ± standard deviation.
- Persist trained model parameters and preprocessing objects for later inference.
- Add structured configuration validation, improved error handling, and tests for the Flask API.
- Add experiment logging and exportable prediction reports.

## References

1. Yeh, I.-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks*. Cement and Concrete Research, 28(12), 1797–1808.
2. Kennedy, J. and Eberhart, R. (1995). *Particle swarm optimization*. Proceedings of the IEEE International Conference on Neural Networks, 1942–1948.
3. Luke, S. (2013). *Essentials of Metaheuristics* (2nd ed.). Section 3.5, Algorithm 39: PSO with Informants.
4. Poli, R., Kennedy, J. and Blackwell, T. (2007). *Particle swarm optimization*. Swarm Intelligence, 1(1), 33–57.
5. Haykin, S. (1999). *Neural Networks: A Comprehensive Foundation* (2nd ed.). Prentice Hall.
6. Goodfellow, I., Bengio, Y. and Courville, A. (2016). *Deep Learning*. MIT Press.
7. Willmott, C. J. and Matsuura, K. (2005). *Advantages of the mean absolute error (MAE) over the root mean square error (RMSE)*. Climate Research, 30(1), 79–82.

---

<div align="center">

**Built as an exploration of swarm intelligence, neural networks, and gradient-free optimization.**

</div>
