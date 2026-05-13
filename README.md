<h1 align="center">
  πG-Sp²GNO
</h1>

<h3 align="center">
  Physics- and Geometry-Aware Spatio-Spectral <br>
  Graph Neural Operator for Time-Independent and Time-Dependent PDEs
</h3>

<p align="center">
  <b>Subhankar Sarkar</b> &nbsp;&middot;&nbsp; <b>Souvik Chakraborty</b>
</p>

<p align="center">
  <sub>
    Yardi School of Artificial Intelligence, IIT Delhi &nbsp;&middot;&nbsp;
    Department of Applied Mechanics, IIT Delhi &nbsp;&middot;&nbsp;
    Grainger College of Engineering, UIUC
  </sub>
</p>

<p align="center">
  <a href="#"><img alt="Paper" src="https://img.shields.io/badge/Journal%20of%20Computational%20Physics-Published-005F73.svg"></a>
  <a href="#"><img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.9-3776AB.svg"></a>
  <a href="#"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-%E2%89%A52.0-EE4C2C.svg"></a>
  <a href="#"><img alt="PyG" src="https://img.shields.io/badge/PyTorch%20Geometric-2.x-3C8DBC.svg"></a>
  <a href="#"><img alt="License" src="https://img.shields.io/badge/license-MIT-2E8B57.svg"></a>
</p>

---

## Abstract

Solving partial differential equations (PDEs) efficiently and accurately remains a cornerstone challenge in science and engineering, especially for problems involving complex geometries and limited labeled data. We introduce a **Physics- and Geometry-Aware Spatio-Spectral Graph Neural Operator (πG-Sp²GNO)** for learning the solution operators of time-independent and time-dependent PDEs. The proposed approach first improves upon the recently developed Sp²GNO by enabling geometry awareness and subsequently exploits the governing physics to learn the underlying solution operator in a **simulation-free** setup. While the spatio-spectral structure present in the proposed architecture allows multiscale learning, two separate strategies for enabling geometry awareness are introduced. For time-dependent problems, we further introduce a novel **hybrid physics-informed loss** that combines a higher-order time-marching scheme with an upscaled theory inspired **stochastic-projection** scheme, allowing accurate integration of physics information into the loss. The performance of the proposed approach is illustrated on a number of benchmark examples involving regular and complex domains, variation in geometry during inference, and time-independent and time-dependent problems.

> **Keywords:** Neural Operator · Physics- and Geometry-Aware Learning · Graph Neural Network · Spectral Graph Neural Network

---

## Contributions

In a nutshell, the key features of the proposed approach are as follows:

- **Geometry awareness.** The proposed πG-Sp²GNO is geometry-aware and hence can **zero-shot generalize to unseen geometries** — a feature with potentially far-reaching consequences in computational mechanics.
- **Physics-informed learning.** πG-Sp²GNO learns directly from the physics of the problems, eliminating the computational bottleneck of data generation. The hybrid loss function used for time-dependent problems also yields better convergence.
- **Stochastic-projection-based gradients.** By leveraging the stochastic-projection method for spatial-gradient computation, πG-Sp²GNO eliminates the reliance on automatic differentiation, removing restrictions on activation functions and improving both efficiency and flexibility.
- **Diverse applicability.** πG-Sp²GNO demonstrates the ability to solve a wide range of PDEs — from time-independent to time-dependent — on **regular, irregular, and variable** domain geometries with structured or unstructured meshes. This breadth surpasses existing physics-informed neural operators.

---

## Architecture

<p align="center">
  <img src="assets/final_diagram_piG_sp2gno.drawio.png" alt="πG-Sp²GNO architecture (Strategy 1: interpolation-based)" width="92%">
  <br>
  <sub><b>Figure 1:</b> πG-Sp²GNO with the interpolation-based encoder (Strategy 1). Boundary information is interpolated onto interior nodes and lifted by a linear encoder before being processed by a stack of Sp² blocks.</sub>
</p>

<p align="center">
  <img src="assets/final_diagram_piG_sp2gno_encoder_1.drawio.png" alt="πG-Sp²GNO-Encoder architecture (Strategy 2: learnable encoder)" width="92%">
  <br>
  <sub><b>Figure 2:</b> πG-Sp²GNO-Encoder with the learnable encoder–decoder (Strategy 2). A coordinate encoder $\mathcal{P}_{\text{coor}}$ and a BC encoder $\mathcal{P}_{\text{BC}}$ produce geometry-aware node features, fused for geometry-varying problems.</sub>
</p>

### Spatio-spectral graph block (Sp²GNO)

Given a graph $\mathcal{G}=(V,E)$ on the discretized domain, every block fuses a **spectral** branch and a **spatial** branch, where $\|$ denotes channel-wise concatenation:

$$
v_0(\mathbf{x}) = P(\{a,\mathbf{x}\}), \qquad
v_{t+1}(\mathbf{x}) = W_c\big[\, v_{t+1}^{\text{spectral}}(\mathbf{x}) \,\|\, v_{t+1}^{\text{spatial}}(\mathbf{x}) \,\big],\qquad
u(\mathbf{x})=Q(v_T(\mathbf{x})).
$$

**Spectral branch — long-range, multiscale.** With $\mathbf{S}_m$ the first $m$ eigenvectors of the normalized graph Laplacian $\mathbf{L}=\mathbf{I}-\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ and a learnable kernel $\mathbf{K}\in\mathbb{R}^{m\times d\times d}$:

$$
v_{j+1}^{\text{spectral}}(\mathbf{x}) = \sigma\Big( \mathbf{S}_m \cdot \mathbf{K}\times_1\big(\mathbf{S}_m^\top v_j(\mathbf{x})\big) + w\left(v_j(\mathbf{x})\right) \Big).
$$

**Spatial branch — short-range, gated message passing.** A learnable gate $\gamma_{uv}$ selects the most informative neighbours:

$$
v_{j+1}^{\text{spatial}}(\mathbf{x})_u = \sum_{v\in\mathcal{N}(u)} \gamma_{uv}\,\mathbf{W}\,v_j(\mathbf{x})_v,
\qquad
\gamma_{uv}=\sigma_2\big(\mathbf{W}_3\,\sigma_1(\mathbf{W}_1[\,\mathbf{h}_v \,\|\, \mathbf{h}_u \,\|\, \mathbf{W}_2 w_{uv}\,])\big).
$$

### Geometry awareness — two strategies

When inputs are defined everywhere, the inductive bias of the graph suffices. When inputs are defined only on $\partial\mathcal{D}$, interior features collapse to zero and geometric information is lost. We therefore propose:

1. **Interpolation-based enrichment (πG-Sp²GNO):** boundary values are interpolated to interior nodes and a simple linear encoder $P$ lifts the result to the latent dimension.
2. **Learnable encoder (πG-Sp²GNO-Encoder):** a coordinate encoder $\mathcal{P}_{\text{coor}}$ and a BC encoder $\mathcal{P}_{\text{BC}}$ produce node-wise embeddings that are fused through a non-linear decoder $F_1$. For variable geometries we further condition $\mathcal{P}_{\text{BC}}$ and $\mathcal{P}_{\text{coor}}$ on the boundary coordinates $x_{\text{BC}}$.

### Physics-informed loss

The total loss couples a PDE-residual term with a boundary term (and an initial-condition term for time-dependent problems):

$$\mathcal{L}_{\text{physics}}(\theta) \,=\, \mathcal{L}_{\text{PDE}} \,+\, \beta \, \mathcal{L}_{\text{BC}},$$

where

$$\mathcal{L}_{\text{PDE}} = \sum_{i=1}^{N_{\text{train}}} \big\| \mathcal{R}^{(i)}(\mathbf{x},a,t,u,\partial_t u,\dots,\partial_x u,\dots,\partial_x^{n} u) \big\|_2^2, \qquad \mathcal{L}_{\text{BC}} = \sum_{i=1}^{N_{\text{train}}} \big\| u^{(i)} - g^{(i)} \big\|_2^2 \text{ on } \partial \mathcal{D}.$$

### Stochastic-projection gradients (no autograd in space)

The presence of ReLU/GELU non-linearities makes spatial autograd brittle. πG-Sp²GNO instead computes spatial derivatives by a **Monte-Carlo upscaled projection** of $u$ over the $N_b$ nearest neighbours of every point $\bar{\mathbf{x}}$ within a search radius $r$:

$$\hat{\mathbf{G}}(\bar{\mathbf{x}}) \,=\, \frac{\partial u(\bar{\mathbf{x}},\theta)}{\partial \mathbf{x}} \,=\, \frac{\sum_{i=1}^{N_b} \big( u(\mathbf{x}_i,\theta) - u(\bar{\mathbf{x}}) \big)(\mathbf{x}_i - \bar{\mathbf{x}})^\top}{\sum_{i=1}^{N_b} (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^\top}.$$

This estimator is **gradient-free** in the spatial coordinates, mesh-agnostic, and precomputed once per geometry.

### Time-dependent systems — Crank–Nicolson + stochastic projection

For an evolution equation $\partial_t u = F(u,a,\mathbf{x},t,\partial_x u, \partial_x^2 u, \ldots)$, πG-Sp²GNO learns the one-step operator $[u_n,u_{n-1},\ldots,u_{n-k}]\mapsto u_{n+1}$ using the Crank–Nicolson identity in the loss:

$$
\mathcal{L}_{\text{PDE}} = \sum_{i=1}^{B}\sum_{n=1}^{N-1}\left\| u_i^{n+1}-u_i^{n} -\tfrac{\Delta t}{2}\Big[F_i^{n+1}+F_i^{n}\Big]\right\|^2.
$$

Spatial derivatives inside $F$ are evaluated by the stochastic projection above; at inference, the network is rolled out **auto-regressively** from $u_0$.

---

## Featured experiment — Darcy flow on a star-shaped domain

We consider the steady Darcy problem on a star-shaped domain $\mathcal{D}$ with a circular hole:

$$
-\nabla \cdot \big(a(x,y)\,\nabla u(x,y)\big)=f(x,y),\qquad (x,y)\in\mathcal{D},
$$

with $a(x,y)=1$, $f(x,y)=10$. A homogeneous Dirichlet condition is imposed on the inner boundary $\partial\mathcal{D}_1$, while the outer boundary carries a random Dirichlet field $g(x,y)$ drawn from a zero-mean Gaussian process with squared-exponential kernel

$$
K(\xi,\xi')=\exp\Big(-\tfrac{(\xi-\xi')^2}{2l^2}\Big).
$$

The goal is to learn the operator $g \mapsto u$. The proposed πG-Sp²GNO attains **N-MSE = 0.0102**, outperforming its closest competitor PI-DCON (0.0411) by ≈ 75%.

<p align="center">
  <img src="assets/darcy_star_test_loss_0.0102.png" alt="Darcy on star — predictions and errors" width="95%">
  <br>
  <sub><b>Figure 3:</b> Predictions for the Darcy equation on a star-shaped domain. Rows (top→bottom): input BC, FEM ground truth, πG-Sp²GNO prediction, point-wise error, for four held-out test samples.</sub>
</p>

---

## Repository layout

```
PI-Sp2GNO_review_1_changing/
├── PI_Sp2GNO/
│   ├── pigno/
│   │   ├── models/          # πG-Sp²GNO architectures (per benchmark)
│   │   ├── experiments/     # train/test scripts for the 9 benchmarks
│   │   │   ├── Poissons/    ├── Darcy_star/        ├── Darcy_3D/
│   │   │   ├── Plate_fixed_geo/ ├── Plate_variable_geo/ ├── Darcy_pentagon/
│   │   │   └── Burgers1D/   └── KS/                └── AllenCahn/
│   │   └── utils/           # stochastic-projection gradient ops, datasets, logging
│   └── baselines/           # PI-DCON, PI-GANO, PI-DeepONet, geo-FNO, DIMON
├── raw_data/                # benchmark datasets (.mat)
├── processed_data/          # cached graphs and Laplacian eigendecompositions
├── Gradient_comparison/     # autograd vs. stochastic-projection figures
├── assets/                  # paper figures for this README
└── logs/                    # training runs & saved checkpoints
```

---

## Installation

```bash
# 1. Clone
git clone https://github.com/<user>/PI-Sp2GNO.git
cd PI-Sp2GNO

# 2. Conda environment (Python ≥ 3.9)
conda create -n BGCN_torch python=3.10 -y
conda activate BGCN_torch

# 3. PyTorch (pick the CUDA build that matches your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. PyTorch Geometric stack
pip install torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.3.0+cu121.html

# 5. Numerics + plotting
pip install numpy scipy matplotlib h5py scikit-learn tqdm
```

---

## Usage — reproducing the Darcy-star benchmark

```bash
conda activate BGCN_torch
cd PI_Sp2GNO/pigno/experiments/Darcy_star
python train_physics_darcy_star.py
```

Other benchmarks follow the same pattern:

| Category | Benchmark | Folder | Entry point |
|---|---|---|---|
| Fixed geometry | Non-homogeneous Poisson | `experiments/Poissons/` | `train_physics_poissons.py` |
|                | Darcy — star            | `experiments/Darcy_star/` | `train_physics_darcy_star.py` |
|                | Darcy — 3-D             | `experiments/Darcy_3D/`   | `train_physics_darcy_3d.py` |
|                | Elastic plate (fixed)   | `experiments/Plate_fixed_geo/` | `train_physics_plate_interpolate_batched.py` |
| Variable geometry | Darcy — pentagons   | `experiments/Darcy_pentagon/`  | `train_physics_darcy_pentagon.py` |
|                   | Plate with holes    | `experiments/Plate_variable_geo/` | `train_physics_plate_hole.py` |
| Time dependent    | Burgers 1-D         | `experiments/Burgers1D/`       | `train_physics_burgers.py` |
|                   | Kuramoto–Sivashinsky| `experiments/KS/`              | `train_physics_KS_time_varrying.py` |
|                   | Allen–Cahn          | `experiments/AllenCahn/`       | `train_physics_allencahn.py` |

Per-benchmark stochastic-projection radius $r$ and neighbour count $N_b$ are listed in the paper (Section 4).

---

## Citation

If this work is useful in your research, please cite:

```bibtex
@article{Sarkar2026PIGSpGNO,
  title   = {Physics- and geometry-aware spatio-spectral graph neural operator
             for time-independent and time-dependent PDEs},
  author  = {Sarkar, Subhankar and Chakraborty, Souvik},
  journal = {Journal of Computational Physics},
  year    = {2026},
  volume  = {TODO},
  pages   = {TODO},
  doi     = {TODO}
}
```

> Update `volume`, `pages`, and `doi` once the final JCP record is assigned.

---

## Contact

For questions, bug reports, or collaboration: open an
[issue](https://github.com/<user>/PI-Sp2GNO/issues)
or write to **Subhankar Sarkar** (`subhankar.sarkar@scai.iitd.ac.in`) or
**Souvik Chakraborty** (`souvik@am.iitd.ac.in`).

<p align="center"><sub>πG-Sp²GNO — one operator. Arbitrary geometries. No spatial autograd.</sub></p>
