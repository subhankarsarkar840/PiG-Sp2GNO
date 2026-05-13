# Moving Least Squares Finite Difference (MLS-FD) Method

## Overview

The Moving Least Squares Finite Difference (MLS-FD) method is a meshless technique for computing spatial derivatives on **irregular, unstructured point clouds**. Unlike traditional finite difference methods that require structured grids, MLS-FD can handle arbitrary point distributions, making it ideal for complex geometries like the star-shaped domain with a central hole in the Darcy flow problem.

---

## Motivation: Why Not Standard Finite Differences?

Standard finite difference formulas rely on **uniform grid spacing**. For example, the central difference approximation for a first derivative is:

$$\frac{\partial u}{\partial x} \approx \frac{u(x+h, y) - u(x-h, y)}{2h}$$

This requires points located exactly at $(x \pm h, y)$, which is not available on irregular meshes. The MLS-FD method overcomes this limitation by:

1. Using **k-nearest neighbors** instead of structured stencils
2. Fitting **local polynomial approximations** via weighted least squares
3. Extracting derivatives from the fitted polynomial coefficients

---

## Mathematical Formulation

### Problem Setup

Given:
- A set of scattered points $\{\mathbf{x}_i\}_{i=1}^N$ where $\mathbf{x}_i = (x_i, y_i) \in \mathbb{R}^2$
- Function values $\{u_i\}_{i=1}^N$ at these points
- Goal: Compute $\nabla u = \left(\frac{\partial u}{\partial x}, \frac{\partial u}{\partial y}\right)$ at each point

### Step 1: Identify Neighbors

For each point $\mathbf{x}_i$, find its $k$ nearest neighbors:
$$\mathcal{N}_i = \{\mathbf{x}_j : j \in \text{k-nearest neighbors of } i\}$$

In our implementation, we use $k = 12$ neighbors.

### Step 2: Local Coordinate System

Define local coordinates relative to the evaluation point $\mathbf{x}_i$:
$$\Delta x_j = x_j - x_i, \quad \Delta y_j = y_j - y_i \quad \text{for } j \in \mathcal{N}_i$$

Similarly for function values:
$$\Delta u_j = u_j - u_i$$

### Step 3: Local Polynomial Approximation

We approximate the function locally using a **linear polynomial**:
$$u(\mathbf{x}) \approx u_i + a \cdot \Delta x + b \cdot \Delta y$$

where $a$ and $b$ are the gradient components we want to find:
$$a = \frac{\partial u}{\partial x}\bigg|_{\mathbf{x}_i}, \quad b = \frac{\partial u}{\partial y}\bigg|_{\mathbf{x}_i}$$

### Step 4: Weighted Least Squares

We find $(a, b)$ by minimizing the **weighted sum of squared residuals**:

$$\min_{a, b} \sum_{j \in \mathcal{N}_i} w_j \left( \Delta u_j - a \cdot \Delta x_j - b \cdot \Delta y_j \right)^2$$

#### Weight Function

The weights $w_j$ are chosen using **inverse distance weighting**:
$$w_j = \frac{1}{d_j^2 + \epsilon}$$

where $d_j = \|\mathbf{x}_j - \mathbf{x}_i\|_2$ is the Euclidean distance and $\epsilon = 10^{-10}$ prevents division by zero.

**Rationale:** Closer neighbors have higher weights, giving more influence to nearby points which better represent the local behavior of the function.

### Step 5: Normal Equations

In matrix form, the weighted least squares problem becomes:

$$\mathbf{A}^T \mathbf{W} \mathbf{A} \begin{pmatrix} a \\ b \end{pmatrix} = \mathbf{A}^T \mathbf{W} \boldsymbol{\Delta u}$$

where:
- $\mathbf{A} \in \mathbb{R}^{k \times 2}$ is the design matrix:
$$\mathbf{A} = \begin{pmatrix} \Delta x_1 & \Delta y_1 \\ \Delta x_2 & \Delta y_2 \\ \vdots & \vdots \\ \Delta x_k & \Delta y_k \end{pmatrix}$$

- $\mathbf{W} \in \mathbb{R}^{k \times k}$ is the diagonal weight matrix:
$$\mathbf{W} = \text{diag}(w_1, w_2, \ldots, w_k)$$

- $\boldsymbol{\Delta u} \in \mathbb{R}^k$ is the function difference vector:
$$\boldsymbol{\Delta u} = (\Delta u_1, \Delta u_2, \ldots, \Delta u_k)^T$$

### Step 6: Solution

The gradient is obtained by solving the $2 \times 2$ linear system:

$$\begin{pmatrix} a \\ b \end{pmatrix} = \left( \mathbf{A}^T \mathbf{W} \mathbf{A} + \lambda \mathbf{I} \right)^{-1} \mathbf{A}^T \mathbf{W} \boldsymbol{\Delta u}$$

where $\lambda = 10^{-8}$ is a small regularization parameter for numerical stability (Tikhonov regularization).

---

## Expanded Form

The normal equations can be written explicitly as:

$$\begin{pmatrix} \sum_j w_j (\Delta x_j)^2 & \sum_j w_j \Delta x_j \Delta y_j \\ \sum_j w_j \Delta x_j \Delta y_j & \sum_j w_j (\Delta y_j)^2 \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} \sum_j w_j \Delta x_j \Delta u_j \\ \sum_j w_j \Delta y_j \Delta u_j \end{pmatrix}$$

---

## Algorithm Summary

```
Algorithm: MLS-FD Gradient Computation
Input: Points {x_i}, Function values {u_i}, Number of neighbors k
Output: Gradients {∇u_i}

For each point i = 1, ..., N:
    1. Find k-nearest neighbors N_i
    2. Compute local coordinates: Δx_j, Δy_j for j ∈ N_i
    3. Compute function differences: Δu_j for j ∈ N_i
    4. Compute weights: w_j = 1/(d_j² + ε)
    5. Build matrices A, W
    6. Solve: (AᵀWA + λI)·[a,b]ᵀ = AᵀW·Δu
    7. Return gradient: ∇u_i = (a, b)
```

---

## Properties and Advantages

### 1. **Meshless Nature**
- No mesh connectivity required
- Works on arbitrary point distributions
- Handles complex geometries naturally

### 2. **Consistency**
For smooth functions, MLS-FD is **consistent**, meaning the approximation error goes to zero as the point spacing decreases:
$$\left\| \nabla u_{\text{MLS}} - \nabla u_{\text{exact}} \right\| = O(h^p)$$
where $h$ is the characteristic spacing and $p$ depends on the polynomial degree.

### 3. **Local Support**
Each gradient computation only uses nearby neighbors, making the method:
- Computationally efficient
- Parallelizable
- Robust to distant outliers

### 4. **Flexibility**
The method can be extended to:
- Higher-order derivatives (by using quadratic or higher polynomials)
- Higher dimensions
- Different weight functions

---

## Comparison with Stochastic Projection Method

| Aspect | MLS-FD | Stochastic Projection |
|--------|--------|----------------------|
| **Neighbor Selection** | k-nearest neighbors | Radius-based neighbors |
| **Basis Functions** | Explicit polynomial basis | Implicit via moment matrix |
| **Weighting** | Inverse distance squared | Equal weights (in basic form) |
| **Formulation** | Least squares minimization | Projection onto coordinate differences |
| **Matrix Size** | 2×2 system per point | nr×nr inverse per point |

Both methods are mathematically related—they both perform weighted linear regression in local neighborhoods. The key differences are in how neighbors are selected and how the weights are applied.

---

## Implementation Notes

### Numerical Stability
- Small regularization ($\lambda = 10^{-8}$) prevents singular matrices
- Using `torch.linalg.solve` is more stable than explicit matrix inversion

### Computational Complexity
- **Per-point cost:** $O(k^2)$ for building and solving the 2×2 system
- **Total cost:** $O(Nk^2 + Nk\log N)$ including k-NN search
- **Memory:** $O(Nk)$ for storing neighbor indices

### Choice of k
- Too small ($k < 3$): Underdetermined system
- Too large: Over-smoothing, slower computation
- Recommended: $k \approx 10-20$ for 2D problems

---

## References

1. Lancaster, P., & Salkauskas, K. (1981). "Surfaces generated by moving least squares methods." *Mathematics of Computation*, 37(155), 141-158.

2. Liszka, T., & Orkisz, J. (1980). "The finite difference method at arbitrary irregular grids and its application in applied mechanics." *Computers & Structures*, 11(1-2), 83-95.

3. Liu, G. R. (2009). *Meshfree Methods: Moving Beyond the Finite Element Method*. CRC Press.

4. Belytschko, T., Krongauz, Y., Organ, D., Fleming, M., & Krysl, P. (1996). "Meshless methods: An overview and recent developments." *Computer Methods in Applied Mechanics and Engineering*, 139(1-4), 3-47.
