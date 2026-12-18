import json
import time
import threading
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. Original ANN & Activation Classes (From your Notebook) ---

class ActivationFunction:
    @staticmethod
    def logistic(x):
        return 1 / (1 + np.exp(-x))
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    @staticmethod
    def tanh(x):
        return np.tanh(x)
    @staticmethod
    def linear(x):
        return x

class ANN:
    def __init__(self, layer_sizes, activations):
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.activations = activations
        self.weights = []
        self.biases = []

        for i in range(self.num_layers - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1])
            b = np.random.randn(1, layer_sizes[i + 1])
            self.weights.append(w)
            self.biases.append(b)

    def activate(self, x, func_name):
        if func_name == 'logistic': return ActivationFunction.logistic(x)
        elif func_name == 'relu': return ActivationFunction.relu(x)
        elif func_name == 'tanh': return ActivationFunction.tanh(x)
        elif func_name == 'linear': return ActivationFunction.linear(x)
        else: raise ValueError(f"Unknown activation function: {func_name}")

    def forward(self, x):
        a = x
        for i in range(self.num_layers - 1):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            a = self.activate(z, self.activations[i])
        return a

    def get_params_vector(self):
        return np.concatenate([w.flatten() for w in self.weights] + [b.flatten() for b in self.biases])

    def set_params_vector(self, vector):
        idx = 0
        for i in range(self.num_layers - 1):
            w_shape = self.weights[i].shape
            b_shape = self.biases[i].shape
            w_size = np.prod(w_shape)
            b_size = np.prod(b_shape)
            self.weights[i] = vector[idx:idx + w_size].reshape(w_shape)
            idx += w_size
            self.biases[i] = vector[idx:idx + b_size].reshape(b_shape)
            idx += b_size

# --- 2. Original PSO Classes (Modified slightly for Progress Callback) ---

class Particle:
    def __init__(self, dim, bounds):
        self.position = np.random.uniform(bounds[0], bounds[1], dim)
        self.velocity = np.zeros(dim)
        self.best_position = self.position.copy()
        self.best_fitness = np.inf

class PSO:
    def __init__(self, fitness_func, dim, swarm_size=20, iterations=50,
                 w=0.7, c1=1.5, c2=1.5, n_informants=3, bounds=(-1, 1)):
        self.fitness_func = fitness_func
        self.dim = dim
        self.swarm_size = swarm_size
        self.iterations = iterations
        self.w, self.c1, self.c2 = w, c1, c2
        self.n_informants = n_informants
        self.bounds = bounds
        self.swarm = [Particle(dim, bounds) for _ in range(swarm_size)]
        self.global_best_position = None
        self.global_best_fitness = np.inf

    def initialize(self):
        for p in self.swarm:
            f = self.fitness_func(p.position)
            p.best_fitness = f
            p.best_position = p.position.copy()
            if f < self.global_best_fitness:
                self.global_best_fitness = f
                self.global_best_position = p.position.copy()

    def optimize(self, progress_callback=None):
        self.initialize()
        fitness_history = []

        for t in range(self.iterations):
            for i, p in enumerate(self.swarm):
                # Informants logic
                informant_indices = np.random.choice(self.swarm_size, self.n_informants, replace=False)
                best_inf = min(informant_indices, key=lambda idx: self.swarm[idx].best_fitness)
                informant_best = self.swarm[best_inf].best_position

                # Updates
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                cognitive = self.c1 * r1 * (p.best_position - p.position)
                social = self.c2 * r2 * (informant_best - p.position)
                p.velocity = self.w * p.velocity + cognitive + social
                p.position += p.velocity
                p.position = np.clip(p.position, self.bounds[0], self.bounds[1])

                # Evaluation
                f = self.fitness_func(p.position)
                if f < p.best_fitness:
                    p.best_fitness = f
                    p.best_position = p.position.copy()
                if f < self.global_best_fitness:
                    self.global_best_fitness = f
                    self.global_best_position = p.position.copy()

            fitness_history.append(self.global_best_fitness)
            
            # Report progress to server
            if progress_callback:
                progress_callback(t + 1, self.global_best_fitness)

        return self.global_best_position, self.global_best_fitness, fitness_history

# --- 3. Flask Server Setup ---

app = Flask(__name__)
CORS(app)

# Global state to hold training status
training_state = {
    "is_training": False,
    "progress": [],
    "current_iter": 0,
    "total_iters": 0,
    "best_fitness": 0,
    "status": "Idle",
    "results": None
}

def run_training_thread(config):
    global training_state
    training_state["is_training"] = True
    training_state["progress"] = []
    training_state["results"] = None
    training_state["status"] = "Preparing Data..."
    
    try:
        # 1. Data Preparation
        try:
            # Try loading file if exists, else use synthetic
            data = pd.read_csv("concrete_data.csv")
            X = data.iloc[:, :-1].values
            y = data.iloc[:, -1].values.reshape(-1, 1)
            training_state["data_source"] = "Concrete CSV"
        except:
            # Synthetic data fallback
            print("CSV not found, generating synthetic data.")
            np.random.seed(42)
            X = np.random.rand(100, 8)
            y = np.sum(X, axis=1, keepdims=True) + np.random.normal(0, 0.1, (100, 1))
            training_state["data_source"] = "Synthetic Data"

        scaler_X = MinMaxScaler()
        scaler_y = MinMaxScaler()
        X_scaled = scaler_X.fit_transform(X)
        y_scaled = scaler_y.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.3, random_state=42)

        # 2. Setup ANN
        # Parse hidden layers from string "10, 10" -> [10, 10]
        hidden_layers = [int(x) for x in config['hidden_layers'].split(',')]
        layer_sizes = [X.shape[1]] + hidden_layers + [1] # Input -> Hidden -> Output
        
        activations = config['activations'].split(',') # e.g. "relu,logistic"
        # Ensure we have enough activations, fill with last if missing
        while len(activations) < len(layer_sizes) - 1:
            activations.append(activations[-1])
        
        ann = ANN(layer_sizes, activations)
        dim = len(ann.get_params_vector())

        # 3. Setup PSO
        def fitness_function(vector):
            ann.set_params_vector(vector)
            y_pred = ann.forward(X_train)
            return mean_absolute_error(y_train, y_pred)

        def progress_callback(iter_num, fitness):
            training_state["current_iter"] = iter_num
            training_state["best_fitness"] = float(fitness)
            training_state["progress"].append({"iteration": iter_num, "fitness": float(fitness)})
            training_state["status"] = f"Training... Iteration {iter_num}/{config['iterations']}"

        training_state["total_iters"] = int(config['iterations'])
        
        pso = PSO(
            fitness_func=fitness_function,
            dim=dim,
            swarm_size=int(config['swarm_size']),
            iterations=int(config['iterations']),
            w=float(config['w']),
            c1=float(config['c1']),
            c2=float(config['c2']),
            n_informants=int(config['n_informants']),
            bounds=(-1, 1)
        )

        # 4. Run Optimization
        best_vector, best_fitness, _ = pso.optimize(progress_callback=progress_callback)

        # 5. Final Evaluation
        ann.set_params_vector(best_vector)
        y_test_pred = ann.forward(X_test)
        
        # Inverse transform for real values
        y_test_true_real = scaler_y.inverse_transform(y_test)
        y_test_pred_real = scaler_y.inverse_transform(y_test_pred)
        
        mae = mean_absolute_error(y_test_true_real, y_test_pred_real)
        r2 = r2_score(y_test_true_real, y_test_pred_real)

        # Prepare scatter plot data
        scatter_data = []
        for true, pred in zip(y_test_true_real.flatten(), y_test_pred_real.flatten()):
            scatter_data.append({"true": float(true), "pred": float(pred)})

        training_state["results"] = {
            "mae": float(mae),
            "r2": float(r2),
            "scatter_data": scatter_data
        }
        training_state["status"] = "Complete"

    except Exception as e:
        training_state["status"] = f"Error: {str(e)}"
        print(e)
    finally:
        training_state["is_training"] = False

@app.route('/start-training', methods=['POST'])
def start_training():
    if training_state["is_training"]:
        return jsonify({"error": "Training already in progress"}), 400
    
    config = request.json
    thread = threading.Thread(target=run_training_thread, args=(config,))
    thread.start()
    return jsonify({"message": "Training started"})

@app.route('/status', methods=['GET'])
def get_status():
    return jsonify(training_state)

if __name__ == '__main__':
    print("Starting PSO-ANN Server on port 5000...")
    app.run(debug=True, port=5000)