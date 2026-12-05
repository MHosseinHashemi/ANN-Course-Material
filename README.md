# My Artificial Neural Networks Course Assignments

**Course:** Artificial Neural Networks (Graduate) — IASBS, Fall 2024  
**Language:** MATLAB

This repository contains the assignments I completed for my graduate Artificial Neural Networks course at IASBS in Fall 2024. Each assignment is organized by number and includes a short description of what I implemented, the key concepts covered, and how to run the code.

---

## Repository Structure

```
.
├── README.md
├── Assignment1/
│   └── main.m
├── Assignment2/
│   ├── GDR.m
│   └── PLR.m
├── Assignment3/
│   └── main.m
├── Assignment4/
│   └── main.m
├── Assignment5/
│   ├── main.m
│   └── iris.data
└── Assignment6/
    ├── main.m
    └── iris.data
```

---

## Assignment 1 — Sigmoid and Gaussian Functions

**File:** `Assignment1/main.m`

### Overview

In this assignment, I implemented and visualized two fundamental transfer/activation functions used in artificial neural networks:

| Function | Formula |
|---|---|
| Sigmoid | $f(x) = \dfrac{1}{1 + e^{-x}}$ |
| Gaussian | $f(x) = a\,e^{-\frac{(x-b)^2}{2c^2}}$ |

I used the input domain `x = -5:0.1:5` and instantiated the Gaussian with default parameters:

- `a = 1` — peak height
- `b = 0` — center (mean)
- `c = 1` — standard deviation

I plotted both functions in a single figure with two vertically stacked subplots.

### Output

<p align="center">
  <img src="https://github.com/user-attachments/assets/62ebaf8b-4766-4a24-b0f5-0389c85c61aa" width="560" alt="Sigmoid and Gaussian functions">
</p>

### Notes

- I used element-wise operations (`exp(-x)` and `(x-b).^2`) so the functions are evaluated vectorially over the full input range.
- The Gaussian parameters are defined at the top of the script, so they can be modified easily to explore different shapes (e.g., varying `c` to change the spread).

---

## Assignment 2 — Generalized Delta Rule & Perceptron Learning Rule

**Files:** `Assignment2/GDR.m`, `Assignment2/PLR.m`

In this assignment, I implemented and compared two classical training rules: the **Generalized Delta Rule** (gradient-based learning with a sigmoid activation) and the **Perceptron Learning Rule** (error-correction with a step activation). I also visualized how the decision boundary evolves over epochs.

### 2.1 — Generalized Delta Rule (`GDR.m`)

I implemented the **Generalized Delta Rule** for a single sigmoid neuron:

$$\Delta w = \eta \cdot (t - o) \cdot o \cdot (1 - o) \cdot x$$

where $t$ is the target, $o$ the output, and $\eta$ the learning rate.

- **Inputs:** `rand(10, 2)` — 10 samples in 2D feature space
- **Labels:** `[1,1,1,1,1,0,0,0,0,0]`
- **Activation:** Sigmoid
- **Learning rate:** `0.5`
- **Max epochs:** `100`
- **Stopping criterion:** training stops when all rounded predictions match the expected outputs.

I plotted the data points, the initial decision boundary, and the boundary after every epoch.

#### Sample Outputs

<table>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/ecddfc03-d108-4e79-be15-d7c4c64575e8" width="420" alt="GDR sample output 1"></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/d91f6e96-a073-4175-bf3f-ab4b48626acd" width="420" alt="GDR sample output 2"></td>
  </tr>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/e04edd68-dd3d-4aa7-ad1b-08f102ef9bc8" width="420" alt="GDR sample output 3"></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/949da43a-3c3d-4413-bb36-f52f92078a5a" width="420" alt="GDR sample output 4"></td>
  </tr>
</table>

### 2.2 — Perceptron Learning Rule (`PLR.m`)

I implemented the **Perceptron Learning Rule** to learn a **NOR gate**:

| Input 1 | Input 2 | Output |
|:-------:|:-------:|:------:|
| 0 | 0 | 1 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | 0 |

- **Activation:** Step function (Heaviside)
- **Learning rate:** `0.1`
- **Epochs:** `15`
- **Weight update:** $w \leftarrow w + \eta\,(t - o)\,x$, with bias updated similarly.

I visualized the input points, the initial decision boundary, intermediate boundaries per epoch, and the final converged boundary.

#### Sample Outputs

<table>
  <tr>
    <td align="center"><img src="https://github.com/user-attachments/assets/422e2eef-96e2-45c4-9bdf-67fb4289ce25" width="420" alt="NOR sample output 1"></td>
    <td align="center"><img src="https://github.com/user-attachments/assets/3cc6c55c-d6d2-463f-b7db-3a65a580ad80" width="420" alt="NOR sample output 2"></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><img src="https://github.com/user-attachments/assets/c07e3069-e25d-494a-96f0-52b311c2c68f" width="420" alt="NOR sample output 3"></td>
  </tr>
</table>

### Notes

- I computed decision boundaries from $w_1 x_1 + w_2 x_2 + b = 0$.
- Both scripts print per-epoch predicted vs. expected outputs to the command window for inspection.
- I drew the initial decision boundary once (green dashed), subsequent epochs in light red, and the final boundary in solid blue (PLR only).

---

## Assignment 3 — Backpropagation on the XOR Problem

**File:** `Assignment3/main.m`

### Overview

In this assignment, I implemented a **multi-layer perceptron (MLP)** trained with the **backpropagation algorithm** to solve the classic **XOR** problem — a non-linearly separable task that a single-layer perceptron cannot solve.

### Network Architecture

- **Input layer:** 2 neurons (the XOR inputs)
- **Hidden layer:** 2 neurons, each with its own weight vector `[w_x, w_y, bias]`
- **Output layer:** 1 neuron with weight vector `[w_h1, w_h2, bias]`
- **Activation:** Hyperbolic tangent (`tansig`); I also included a sigmoid alternative (commented out) for comparison.

### Training Setup

- **Learning rate:** `0.15`
- **Max epochs:** `100,000`
- **Convergence threshold:** `1e-3` (on the summed squared error)
- **Preprocessing:** Min–max scaling of the input features to $[0, 1]$
- **Error function:** $E = \tfrac{1}{2}(t - o)^2$ accumulated over all samples

### Backpropagation Steps

For each sample, I performed:

1. **Forward pass** through both hidden neurons and the output neuron.
2. **Output-layer delta:** $\delta_2 = (t - o)\,o\,(1 - o)$.
3. **Output weights update:** $w_2 \leftarrow w_2 + \eta\,\delta_2\,h$.
4. **Hidden-layer deltas:** $\delta_{1,k} = \delta_2\,w_{2,k}\,h_k(1 - h_k)$.
5. **Hidden weights update:** $w_{1,k} \leftarrow w_{1,k} + \eta\,\delta_{1,k}\,x$.

### Sample Output

<p align="center">
  <img src="https://github.com/user-attachments/assets/a69ea79d-4f47-4eaf-935f-600b0fd3b9d2" width="480" alt="XOR backpropagation output">
</p>

### Notes

- I logged per-epoch and per-sample predictions vs. targets to the command window.
- Convergence is checked against the accumulated epoch error; if the threshold is never reached, the loop finishes after `100,000` epochs and reports that no solution was found.
- The `+1.5` offsets in the decision-boundary equations are a plotting convenience for the `plotpv` coordinate frame.
- Although at the time of writing this code, the model as expected didn't find a decision boundary; in a later variant we solved the problem by modifying the gates.

---

## Assignment 4 — Function Approximation with `fitnet` and Resilient Backpropagation

**File:** `Assignment4/main.m`

### Overview

In this assignment, I used MATLAB's `fitnet` to approximate the non-linear target function

$$y = \sin(x) + x\cos(3x)$$

over the domain $x \in [-6, 6]$ using a feedforward neural network trained with **Resilient Backpropagation** (`trainrp`).

### Network and Training Setup

- **Hidden layer:** 15 neurons (`fitnet(15)`)
- **Training function:** `trainrp` (Resilient Backpropagation)
- **Max epochs:** `1,000`
- **Validation checks:** `max_fail = 10`
- **Data splitting:** 80% training / 10% validation / 10% test (`net.divideParam`)
- I also included an optional manual train/test split using `randperm` as commented code for comparison.

### Workflow

1. Generate input/target data from the analytic function.
2. Create and configure the `fitnet` network.
3. Train the network with `train(net, x, y)`.
4. Evaluate network outputs and compute performance with `perform`.
5. Generate a dense prediction over `range = -6:0.05:6`.

### Model Architecture

<p align="center">
  <img src="https://github.com/user-attachments/assets/ee102ec8-e6d5-49c9-b5a0-92e449301e3e" width="220" alt="Fitnet model architecture">
</p>

### Training Progress

<table>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/a780735b-e0c9-4f5f-81dc-31a5fea403f1" width="420" alt="Performance after 5 epochs"><br>
      <sub><b>After 5 epochs</b></sub>
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/4785b5da-8ef3-47ed-af1e-133f6d3c23a2" width="420" alt="Performance after 10 epochs"><br>
      <sub><b>After 10 epochs</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/766f0e71-4f12-4714-8032-7b8628cb5ffc" width="420" alt="Performance after 15 epochs"><br>
      <sub><b>After 15 epochs</b></sub>
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/489506c7-2930-472a-88d1-2584277b223b" width="420" alt="Performance after 50 epochs"><br>
      <sub><b>After 50 epochs</b></sub>
    </td>
  </tr>
</table>

### Notes

- This assignment requires the **Deep Learning Toolbox** (for `fitnet`, `train`, `trainrp`, and `perform`).
- The commented block demonstrates an alternative manual data-splitting strategy using `randperm`, `train_idx`, and `test_idx`.

---

## Assignment 5 — Iris Classification with an RBF Network

**Files:** `Assignment5/main.m`, `Assignment5/iris.data`

### Overview

In this assignment, I implemented a **Radial Basis Function (RBF) network** from scratch to classify the **Iris dataset** into three species (*Iris-setosa*, *Iris-versicolor*, *Iris-virginica*). I obtained the RBF centers via **K-means clustering** and solved the output layer weights in closed form using the **pseudoinverse**.

### Data Preprocessing

1. **Loading:** I parsed `iris.data` with `textscan` (4 numeric features + 1 string class label, 150 samples).
2. **One-hot encoding:** I mapped class strings to a 3-dimensional one-hot vector, and also to numeric labels `{1, 2, 3}` for reference.
3. **EDA:** I produced two scatter plots visualizing Petal Length vs. Petal Width and Sepal Length vs. Sepal Width.
4. **Train/test split:** 80% / 20% hold-out using `cvpartition`.

### RBF Network Construction

| Component | Formula / Setup |
|---|---|
| **Centers** | $k = 3$ clusters computed on the training set with `kmeans` |
| **Dispersion** ($\sigma$) | $\sigma = \dfrac{d_{\max}}{\sqrt{2k}}$ — applied uniformly to all kernels |
| **Hidden-layer activation** | $\varphi_j(x) = \exp\!\left(-\dfrac{\lVert x - C_j \rVert^2}{2\sigma_j^2}\right)$ |
| **Output weights** | $W = \Phi^{+} Y$ — where $\Phi$ is the training-set kernel matrix, $Y$ is the one-hot label matrix, and $\Phi^{+}$ is the Moore–Penrose pseudoinverse |

### Prediction and Evaluation

- I computed test-set kernels against the same centers and dispersions.
- I passed outputs through **softmax** and selected the class with the highest probability via `max`.
- Final accuracy:

$$\text{Accuracy} = \frac{\text{correct predictions}}{\text{test samples}} \times 100$$

### Visualizations

<table>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/11552eca-8172-47fa-bcb4-1c756ed07363" width="420" alt="Petal Length vs. Petal Width scatter"><br>
      <sub><b>Figure 1 — Petal Length vs. Petal Width</b></sub>
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/72d6ce45-b2f4-4793-83f1-a5728cd86c94" width="420" alt="Sepal Length vs. Sepal Width scatter"><br>
      <sub><b>Figure 2 — Sepal Length vs. Sepal Width</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="https://github.com/user-attachments/assets/393a3f3c-a4dd-4c2d-9662-d68128bf3d6e" width="560" alt="K-means cluster regions over Petal Length–Width plane"><br>
  <sub><b>Figure 3 — K-means cluster regions over the Petal Length–Width plane, with training samples overlaid</b></sub>
</p>

### Notes

- I used only Petal Length and Petal Width for the K-means/decision-region visualization (Figure 3); all four features were used for RBF training and evaluation.
- The script prints the final accuracy to the command window.
- This assignment requires the **Statistics and Machine Learning Toolbox** (`kmeans`, `cvpartition`, `gscatter`).

---

## Assignment 6 — Iris Clustering with a Self-Organizing Map (Final Project)

**Files:** `Assignment6/main.m`, `Assignment6/iris.data`

### Overview

In my final project, as requested, I implemented a **Self-Organizing Map (SOM)** from scratch to cluster the **Iris dataset** (all four numeric features) into an unsupervised topological map. I trained a 2D grid of neurons competitively so that similar samples activate nearby neurons, producing an ordered, topology-preserving representation of the data.

### Network Structure

- **Grid size:** `15 × 15` neurons
- **Weight vectors:** One `n = 4`-dimensional weight vector per neuron, randomly initialized
- **Input:** One randomly sampled data point per iteration (stochastic SOM training)

### Training Schedule

| Parameter | Symbol | Value / Formula |
|---|---|---|
| Epochs | — | $300$ |
| Initial neighborhood width | $W_0$ | $8$ |
| Learning rate | $\eta(t)$ | Linear decay from $a_{\max} = 0.9$ to $a_{\min} = 0.1$ |
| Width time constant | $T_w$ | $T_w = \dfrac{\text{epochs}}{\ln W_0}$ |
| Neighborhood variance | $\sigma^2(t)$ | $\sigma^2(t) = \left(W_0 \, e^{-t / T_w}\right)^2$ |

### Algorithm per Iteration

| Step | Description | Formula |
|:---:|---|---|
| **1** | **Sample:** pick a random input vector $x$ from the dataset. | — |
| **2** | **Winner selection:** find the neuron whose weight vector is closest to $x$ by Euclidean distance — the **Best Matching Unit (BMU)**. | — |
| **3** | **Neighborhood function:** $h_{c,i} = 1$ for the winner; for every other neuron, the activation decays with grid distance $d_{c,i}$ from the winner. | $h_{c,i} = \exp\left(-\dfrac{d_{c,i}^{2}}{2\sigma^{2}(t)}\right)$ |
| **4** | **Weight update:** move every neuron's weight vector toward the input, scaled by the learning rate and neighborhood activation. | $w_i \leftarrow w_i + \eta(t)\,h_{c,i}\,(x - w_i)$ |

where $d_{c,i}$ is the squared grid distance between neuron $i$ and the winning neuron, and $\sigma^{2}(t)$ is the neighborhood variance from the schedule above.

### Visualization

<p align="center">
  <img src="https://github.com/user-attachments/assets/4e7cdeb3-6f62-4af1-9ffc-820005cbd31d" width="840" alt="SOM grid unfolding over the Iris feature space">
</p>

- **Figure 1:** The Iris dataset plotted on the first two features (Sepal Length vs. Sepal Width) as the reference point cloud.
- I overlaid the SOM grid **in feature space** (first two weight dimensions), drawing grid lines between neighboring neurons.
- The plot refreshes **each epoch** (with `pause(0.05)` and deletion of the previous frame), producing an animated view of how the map unfolds and organizes itself over training.

### Notes

- Although the SOM is trained on all 4 features, the animation projects neuron weights onto the first two (Sepal Length, Sepal Width) for 2D visualization.
- The training schedule is fully parameterized at the top of the script (`som_row`, `som_col`, `epoch`, `width_initial`, `a_max`, `a_min`), making it easy to experiment with grid size, neighborhood size, and learning-rate profiles.
- `iris.data` must reside in the same folder as `main.m` (the script opens it with `fopen('iris.data')`).
- No toolboxes are required — I implemented the SOM entirely from scratch.

---

## Requirements

- **Deep Learning Toolbox** required for Assignment 4 (`fitnet`, `trainrp`, `perform`).
- **Statistics and Machine Learning Toolbox** required for Assignment 5 (`kmeans`, `cvpartition`, `gscatter`).
