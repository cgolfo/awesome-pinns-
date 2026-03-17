# awesome-pinns-

# Physics-Informed Neural Networks: A Comprehensive Literature Review

Physics-informed neural networks (PINNs) embed governing physical laws directly into neural network loss functions, enabling mesh-free PDE solving with remarkably little data. Since the canonical 2019 paper by Raissi, Perdikaris, and Karniadakis — now exceeding **16,000 citations** — the field has exploded across fluid dynamics, solid mechanics, geophysics, electromagnetics, and beyond. Yet serious training challenges persist: spectral bias, gradient pathologies, loss imbalances, and outright convergence failures on stiff or chaotic systems remain active frontiers. This review catalogs **~65 key papers** across the foundational landscape and the training/optimization literature, then identifies **8 concrete research gaps** ripe for novel contributions.

---

## Section 1: Foundational and survey papers

### 1.1 The canonical PINN framework

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 1 | Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear PDEs | Raissi, Perdikaris, Karniadakis | 2017 | [arXiv:1711.10561](https://arxiv.org/abs/1711.10561) | First preprint introducing PINNs for data-driven forward solutions of nonlinear PDEs. |
| 2 | Physics Informed Deep Learning (Part II): Data-driven Discovery of Nonlinear PDEs | Raissi, Perdikaris, Karniadakis | 2017 | [arXiv:1711.10566](https://arxiv.org/abs/1711.10566) | Companion paper establishing data-driven discovery of PDE coefficients from sparse observations. |
| 3 | Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations | Raissi, Perdikaris, Karniadakis | 2019 | [DOI:10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045) | **The canonical PINN paper** (~16,000 citations); consolidates continuous-time and discrete-time formulations with demos on Burgers, Schrödinger, and Navier-Stokes. |
| 4 | Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations | Raissi, Yazdani, Karniadakis | 2020 | [DOI:10.1126/science.aaw4741](https://doi.org/10.1126/science.aaw4741) | Landmark *Science* paper demonstrating PINNs infer velocity/pressure from passive flow visualizations without explicit boundary conditions. |
| 5 | Artificial neural networks for solving ordinary and partial differential equations | Lagaris, Likas, Fotiadis | 1998 | [DOI:10.1109/72.712178](https://doi.org/10.1109/72.712178) | Historical precursor (~5,000 citations); first systematic proposal of NNs for solving ODEs/PDEs via trial solutions satisfying boundary conditions. |
| 6 | Solving high-dimensional partial differential equations using deep learning | Han, Jentzen, E | 2018 | [DOI:10.1073/pnas.1718942115](https://doi.org/10.1073/pnas.1718942115) | Showed deep learning solves PDEs in 100+ dimensions via stochastic control reformulation; foundational for the broader scientific ML field. |
| 7 | DGM: A deep learning algorithm for solving partial differential equations | Sirignano, Spiliopoulos | 2018 | [DOI:10.1016/j.jcp.2018.08.029](https://doi.org/10.1016/j.jcp.2018.08.029) | Proposed the Deep Galerkin Method — a mesh-free algorithm for high-dimensional PDEs using random sampling and modified LSTM, developed in parallel with PINNs. |

### 1.2 Major survey and review papers

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 8 | Physics-informed machine learning | Karniadakis, Kevrekidis, Lu, Perdikaris, Wang, Yang | 2021 | [DOI:10.1038/s42254-021-00314-5](https://doi.org/10.1038/s42254-021-00314-5) | Authoritative *Nature Reviews Physics* survey (~5,000 citations) covering PINNs, operator learning, and physics-inspired architectures. |
| 9 | Scientific Machine Learning through Physics-Informed Neural Networks: Where we are and What's next | Cuomo, Schiano di Cola, Giampaolo, Rozza, Raissi, Piccialli | 2022 | [arXiv:2201.05624](https://arxiv.org/abs/2201.05624) | Most-cited PINN survey (~2,500 citations); covers building blocks, variants (VPINN, CPINN, XPINN), learning theory, and toolsets. |
| 10 | Physics-informed neural networks for PDE problems: a comprehensive review | Multiple authors | 2025 | [DOI:10.1007/s10462-025-11322-7](https://doi.org/10.1007/s10462-025-11322-7) | Recent comprehensive overview covering architectures, data resampling, loss functions, feature embeddings, and future directions. |
| 11 | From PINNs to PIKANs: Recent Advances in Physics-Informed Machine Learning | Toscano, Oommen, Varghese, Zou, Ahmadi Daryakenari, Wu, Karniadakis | 2024 | [arXiv:2410.13228](https://arxiv.org/abs/2410.13228) | Reviews evolution from PINNs through neural operators to Kolmogorov-Arnold Network (KAN)-based physics-informed architectures. |
| 12 | PINNacle: A Comprehensive Benchmark of Physics-Informed Neural Networks for Solving PDEs | Hao et al. | 2024 | NeurIPS 2024 | Standardized benchmark evaluating PINNs across 15 canonical PDEs with 20+ method variants; essential for reproducible comparison. |

### 1.3 Key PINN variants and extensions

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 13 | DeepXDE: A deep learning library for solving differential equations | Lu, Meng, Mao, Karniadakis | 2021 | [DOI:10.1137/19M1274067](https://doi.org/10.1137/19M1274067) | Most widely-used open-source PINN library (~3,000 citations); introduced residual-based adaptive refinement (RAR). |
| 14 | Variational Physics-Informed Neural Networks For Solving Partial Differential Equations | Kharazmi, Zhang, Karniadakis | 2019 | [arXiv:1912.00873](https://arxiv.org/abs/1912.00873) | Introduced VPINNs — Petrov-Galerkin formulation reducing derivative orders via integration by parts. |
| 15 | hp-VPINNs: Variational Physics-Informed Neural Networks With Domain Decomposition | Kharazmi, Zhang, Karniadakis | 2021 | [DOI:10.1016/j.cma.2020.113547](https://doi.org/10.1016/j.cma.2020.113547) | Extended VPINNs with hp-refinement for local learning with global approximation. |
| 16 | Conservative physics-informed neural networks on discrete domains for conservation laws | Jagtap, Kharazmi, Karniadakis | 2020 | [DOI:10.1016/j.cma.2020.113028](https://doi.org/10.1016/j.cma.2020.113028) | Introduced cPINNs using domain decomposition with flux continuity, enabling parallel training while preserving conservation. |
| 17 | Extended Physics-Informed Neural Networks (XPINNs) | Jagtap, Karniadakis | 2020 | [DOI:10.4208/cicp.OA-2020-0164](https://doi.org/10.4208/cicp.OA-2020-0164) | Generalized PINNs via arbitrary space-time domain decomposition with separate networks per subdomain. |
| 18 | fPINNs: Fractional Physics-Informed Neural Networks | Pang, Lu, Karniadakis | 2019 | [DOI:10.1137/18M1229845](https://doi.org/10.1137/18M1229845) | Extended PINNs to fractional PDEs; first systematic PINN convergence study. |
| 19 | B-PINNs: Bayesian Physics-Informed Neural Networks | Yang, Meng, Karniadakis | 2021 | [arXiv:2003.06097](https://arxiv.org/abs/2003.06097) | Bayesian PINNs providing uncertainty quantification for forward/inverse problems with noisy data. |
| 20 | SciANN: A Keras/TensorFlow wrapper for scientific computations | Haghighat, Juanes | 2021 | [DOI:10.1016/j.cma.2020.113552](https://doi.org/10.1016/j.cma.2020.113552) | High-level Python package facilitating PINN implementation for scientific computing. |

### 1.4 Neural operators and operator learning

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 21 | Learning nonlinear operators via DeepONet | Lu, Jin, Pang, Zhang, Karniadakis | 2021 | [arXiv:1910.03193](https://arxiv.org/abs/1910.03193) | Introduced DeepONet (~2,500 citations) learning operator mappings between function spaces using branch-trunk architecture. |
| 22 | Fourier Neural Operator for Parametric Partial Differential Equations | Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart, Anandkumar | 2021 | [arXiv:2010.08895](https://arxiv.org/abs/2010.08895) | **FNO** (~5,000 citations); resolution-invariant operator learning in Fourier space, up to 1000× faster than classical solvers. |
| 23 | Neural Operator: Learning Maps Between Function Spaces | Kovachki, Li, Liu, Azizzadenesheli, Bhattacharya, Stuart, Anandkumar | 2023 | [arXiv:2108.08481](https://arxiv.org/abs/2108.08481) | Unified theoretical framework and universal approximation theorem for neural operators. |

### 1.5 Domain-specific application papers

**Fluid dynamics / CFD**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 24 | NSFnets: Physics-informed neural networks for the incompressible Navier-Stokes equations | Jin, Cai, Li, Karniadakis | 2021 | [arXiv:2003.06496](https://arxiv.org/abs/2003.06496) | Developed velocity-pressure and vorticity-velocity formulations for incompressible flows from laminar to turbulent regimes. |
| 25 | Physics-informed neural networks (PINNs) for fluid mechanics: A review | Cai, Mao, Wang, Yin, Karniadakis | 2021 | [arXiv:2105.09506](https://arxiv.org/abs/2105.09506) | Comprehensive review demonstrating PINN effectiveness for inverse fluid mechanics including 3D wakes and biomedical flows. |
| 26 | Surrogate modeling for fluid flows based on physics-constrained deep learning without simulation data | Sun, Gao, Pan, Wang | 2020 | [DOI:10.1016/j.cma.2019.112732](https://doi.org/10.1016/j.cma.2019.112732) | Data-free PINN-based CFD surrogate for pipe, stenotic, and aneurysmal flows. |

**Heat transfer**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 27 | Physics-Informed Neural Networks for Heat Transfer Problems | Cai, Wang, Wang, Perdikaris, Karniadakis | 2021 | [DOI:10.1115/1.4050542](https://doi.org/10.1115/1.4050542) | Seminal paper applying PINNs to conduction, convection, Stefan problems, and industrial thermal applications. |
| 28 | A physics-informed machine learning approach for solving heat transfer equation in advanced manufacturing | Zobeiry, Humfeld | 2021 | [DOI:10.1016/j.engappai.2021.104232](https://doi.org/10.1016/j.engappai.2021.104232) | Applied PINNs to heat transfer in advanced manufacturing thermal management. |

**Wave propagation / seismology**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 29 | Physics-Informed Neural Networks (PINNs) for Wave Propagation and Full Waveform Inversions | Rasht-Behesht, Huber, Shukla, Karniadakis | 2022 | [DOI:10.1029/2021JB023120](https://doi.org/10.1029/2021JB023120) | First systematic PINN application to acoustic wave propagation and full waveform inversion in seismology. |
| 30 | Physics-informed neural network for ultrasound nondestructive quantification of surface breaking cracks | Shukla, Di Leoni, Blackshire, Sparkman, Karniadakis | 2020 | [DOI:10.1007/s10921-020-00705-1](https://doi.org/10.1007/s10921-020-00705-1) | PINNs for inverse wave scattering in nondestructive evaluation, inferring crack geometry from ultrasonic data. |

**Solid mechanics / biomechanics**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 31 | A physics-informed deep learning framework for inversion and surrogate modeling in solid mechanics | Haghighat, Raissi, Moure, Gomez, Juanes | 2021 | [DOI:10.1016/j.cma.2020.113741](https://doi.org/10.1016/j.cma.2020.113741) | Foundational PINN work for linear elasticity and elastoplasticity with parameter identification. |
| 32 | Non-invasive inference of thrombus material properties with physics-informed neural networks | Yin, Zheng, Humphrey, Karniadakis | 2021 | [DOI:10.1016/j.cma.2020.113603](https://doi.org/10.1016/j.cma.2020.113603) | PINNs infer permeability and viscoelastic modulus from thrombus deformation using coupled Cahn-Hilliard and Navier-Stokes. |
| 33 | An energy approach to the solution of PDEs in computational mechanics via machine learning | Samaniego, Anitescu, Goswami, Nguyen-Thanh, Guo, Hamdia, Zhuang, Rabczuk | 2020 | [DOI:10.1016/j.cma.2019.112790](https://doi.org/10.1016/j.cma.2019.112790) | Introduced the Deep Energy Method (DEM) for computational mechanics via variational energy minimization. |
| 34 | Transfer learning enhanced physics informed neural network for phase-field modeling of fracture | Goswami, Anitescu, Chakraborty, Rabczuk | 2020 | [DOI:10.1016/j.tafmec.2019.102447](https://doi.org/10.1016/j.tafmec.2019.102447) | Combined PINNs with transfer learning for phase-field fracture in quasi-brittle materials. |

**Electromagnetics**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 35 | Physics-informed neural networks for inverse problems in nano-optics and metamaterials | Chen, Lu, Karniadakis, Dal Negro | 2020 | [DOI:10.1364/OE.384875](https://doi.org/10.1364/OE.384875) | Pioneering PINN application to inverse scattering in photonic metamaterials via Helmholtz encoding. |
| 36 | MaxwellNet: Physics-driven deep neural network training based on Maxwell's equations | Lim, Psaltis | 2022 | [DOI:10.1063/5.0071616](https://doi.org/10.1063/5.0071616) | Physics-driven DNN solving Maxwell's equations without conventional EM solvers for lens design and light scattering. |
| 37 | Magnetostatics and micromagnetics with physics informed neural networks | Kovacs, Exl, Kornell, Fischbacher, et al. | 2022 | [DOI:10.1016/j.jmmm.2021.168951](https://doi.org/10.1016/j.jmmm.2021.168951) | Applied PINNs to magnetostatic and micromagnetic problems for magnetic device modeling. |

**Geophysics / subsurface flow**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 38 | Limitations of physics informed machine learning for nonlinear two-phase transport in porous media | Fuks, Tchelepi | 2020 | [DOI:10.1615/JMachLearnModelComput.2020033547](https://doi.org/10.1615/JMachLearnModelComput.2020033547) | Critical study identifying PINN limitations for Buckley-Leverett two-phase flow with shocks; proposed artificial diffusion as remedy. |
| 39 | Physics-informed deep neural networks for learning parameters and constitutive relationships in subsurface flow | Tartakovsky, Marrero, Perdikaris, Tartakovsky, Barajas-Solano | 2020 | [DOI:10.1029/2019WR026731](https://doi.org/10.1029/2019WR026731) | PINNs for learning constitutive relationships and hydraulic conductivity from sparse head measurements. |
| 40 | Physics-informed neural network method for forward and backward advection-dispersion equations | He, Tartakovsky | 2021 | [DOI:10.1029/2020WR029479](https://doi.org/10.1029/2020WR029479) | PINNs solve both forward and time-reversed advection-dispersion for groundwater contaminant source identification. |

**Inverse problems / parameter identification**

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 41 | Physics-Informed Neural Networks with Hard Constraints for Inverse Design | Lu, Pestourie, Yao, Wang, Verdugo, Johnson | 2021 | [DOI:10.1137/21M1397908](https://doi.org/10.1137/21M1397908) | Introduced hPINNs using augmented Lagrangian for topology optimization under PDE constraints. |
| 42 | Physics-informed machine learning: case studies for weather and climate modelling | Kashinath, Mustafa, Albert, Wu, et al. | 2021 | [DOI:10.1098/rsta.2020.0093](https://doi.org/10.1098/rsta.2020.0093) | Major survey of 10 case studies of physics-informed ML for weather/climate processes. |

---

## Section 2: Training and optimization challenges

### 2.1 Failure mode characterization

The PINN community has moved from initial optimism to rigorous interrogation of when and why PINNs break. The foundational failure-mode papers reveal that soft PDE constraints produce deeply ill-conditioned optimization landscapes, especially for convection-dominated, stiff, and chaotic systems.

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 43 | Characterizing possible failure modes in physics-informed neural networks | Krishnapriyan, Gholami, Zhe, Kirby, Mahoney | 2021 | [arXiv:2109.01050](https://arxiv.org/abs/2109.01050) | **NeurIPS 2021**: Showed PINNs fail on convection/reaction/diffusion not from limited expressivity but from ill-conditioned loss landscapes; proposed curriculum and sequence-to-sequence learning. |
| 44 | An Expert's Guide to Training Physics-informed Neural Networks | Wang, Sankaran, Wang, Perdikaris | 2023 | [arXiv:2308.08468](https://arxiv.org/abs/2308.08468) | Comprehensive practical guide consolidating best practices: modified MLPs, Fourier features, causal training, and NTK-based loss weighting. |
| 45 | Mitigating Propagation Failures in PINNs using Retain-Resample-Release (R3) Sampling | Daw, Bu, Wang, Perdikaris, Karpatne | 2023 | ICML 2023 | Identified that PINN training relies on "propagation" from boundary/initial conditions inward; R3 sampling prevents convergence to trivial solutions. |
| 46 | The Challenges of the Nonlinear Regime for Physics-Informed Neural Networks | (Multiple authors) | 2024 | [NeurIPS 2024](https://openreview.net/forum?id=FY6vPtITtE) | Proved that NTK theory breaks down for nonlinear PDEs: the kernel is random at initialization and non-constant during training, and the Hessian does not vanish even at infinite width. |

### 2.2 Neural tangent kernel analysis

NTK-based analysis has become the primary theoretical lens for understanding PINN training dynamics. These papers revealed that **different loss components converge at vastly different rates**, creating a fundamental optimization imbalance.

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 47 | When and why PINNs fail to train: A neural tangent kernel perspective | Wang, Yu, Perdikaris | 2022 | [arXiv:2007.14527](https://arxiv.org/abs/2007.14527) | Derived the PINN NTK; proved convergence rate discrepancies between PDE and BC/IC loss terms; proposed NTK-eigenvalue-based adaptive training. ~1,200 citations. |
| 48 | Understanding and mitigating gradient flow pathologies in physics-informed neural networks | Wang, Teng, Perdikaris | 2021 | [arXiv:2001.04536](https://arxiv.org/abs/2001.04536) | Identified numerical stiffness in gradient flow causing imbalanced back-propagated gradients; proposed learning rate annealing achieving 50–100× accuracy gains. ~1,500 citations. |

### 2.3 Loss balancing and adaptive weighting

The multi-objective nature of PINN loss functions — combining PDE residual, boundary, initial condition, and data terms — creates a loss balancing problem analogous to multi-task learning. Multiple competing strategies have emerged.

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 49 | Self-Adaptive Physics-Informed Neural Networks using a Soft Attention Mechanism | McClenny, Braga-Neto | 2023 | [arXiv:2009.04544](https://arxiv.org/abs/2009.04544) | SA-PINNs with trainable per-point loss weights acting as soft attention, automatically focusing on difficult spatial regions. |
| 50 | Multi-Objective Loss Balancing for Physics-Informed Deep Learning (ReLoBRaLo) | Bischof, Kraus | 2025 | [arXiv:2110.09813](https://arxiv.org/abs/2110.09813) | Proposed Relative Loss Balancing with Random Lookback — gradient-statistics-free adaptive balancing outperforming LRA, GradNorm, and SoftAdapt. |
| 51 | Self-adaptive loss balanced Physics-informed neural networks | Xiang, Peng, Liu, Yao | 2022 | [DOI:10.1016/j.neucom.2022.05.015](https://doi.org/10.1016/j.neucom.2022.05.015) | Gaussian probabilistic models for self-adaptive loss weighting via MLE, reducing error by ~two orders of magnitude. |
| 52 | Inverse Dirichlet weighting enables reliable training of physics informed neural networks | Maddu, Sturm, Müller, Sbalzarini | 2022 | [DOI:10.1088/2632-2153/ac3f61](https://doi.org/10.1088/2632-2153/ac3f61) | Inverse Dirichlet weighting yields orders-of-magnitude improvement; applied to active turbulence models. |

### 2.4 Causal and temporal training strategies

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 53 | Respecting causality is all you need for training physics-informed neural networks | Wang, Sankaran, Perdikaris | 2024 | [arXiv:2203.07404](https://arxiv.org/abs/2203.07404) | **Key paper**: NTK analysis reveals PINNs have implicit bias to minimize residuals at later times first (violating causality); temporal causal weights enabled PINNs to solve chaotic Lorenz, Kuramoto-Sivashinsky, and turbulent Navier-Stokes for the first time. |
| 54 | Solving Allen-Cahn and Cahn-Hilliard equations using adaptive physics informed neural networks | Wight, Zhao | 2020 | [arXiv:2007.04542](https://arxiv.org/abs/2007.04542) | Early example of time-adaptive/curriculum training approaches for phase-field equations. |

### 2.5 Collocation point strategies and adaptive sampling

How and where to place training points is critical for PINN convergence. The field has moved from uniform random sampling to sophisticated residual-driven and failure-informed strategies.

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 55 | A comprehensive study of non-adaptive and residual-based adaptive sampling for PINNs | Wu, Zhu, Tan, Kartha, Lu | 2023 | [DOI:10.1016/j.cma.2022.115671](https://doi.org/10.1016/j.cma.2022.115671) | **Definitive benchmark**: 10 sampling methods across 6,000+ simulations; proposed RAD and RAR-D methods with significant accuracy improvements. |
| 56 | Failure-informed adaptive sampling for PINNs | Gao, Yan, Zhou | 2023 | [arXiv:2210.00279](https://arxiv.org/abs/2210.00279) | Defines failure probability from PDE residuals (inspired by reliability analysis); importance sampling with rigorous error bounds. |
| 57 | Physics-informed neural networks with residual/gradient-based adaptive sampling for sharp solutions | Mao, Meng | 2023 | [DOI:10.1007/s10483-023-2994-7](https://doi.org/10.1007/s10483-023-2994-7) | Two adaptive sampling methods based on residuals and solution gradients for capturing sharp features. |

### 2.6 Architecture innovations for better training

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 58 | On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with PINNs | Wang, Wang, Perdikaris | 2021 | [arXiv:2012.10047](https://arxiv.org/abs/2012.10047) | Analyzed spectral bias via NTK eigenvectors; introduced **multi-scale Fourier features** and the **modified MLP** architecture that overcomes spectral bias for multi-scale PDEs. |
| 59 | Adaptive activation functions accelerate convergence in deep and physics-informed neural networks | Jagtap, Kawaguchi, Karniadakis | 2020 | [arXiv:1906.01170](https://arxiv.org/abs/1906.01170) | Trainable scaling parameter in activation functions dynamically reshapes the loss landscape, significantly accelerating early training convergence. |
| 60 | Locally adaptive activation functions with slope recovery | Jagtap, Kawaguchi, Karniadakis | 2020 | [DOI:10.1098/rspa.2020.0334](https://doi.org/10.1098/rspa.2020.0334) | Extended adaptive activations to layer-wise and neuron-wise local adaptation with slope recovery loss term. |
| 61 | PirateNets: Physics-informed Deep Learning with Residual Adaptive Networks | Wang, Li, Chen, Perdikaris | 2024 | [arXiv:2402.00326](https://arxiv.org/abs/2402.00326) | Identified unstable derivative training in deep PINNs; proposed adaptive residual connections and physics-informed initialization achieving state-of-the-art results. |
| 62 | Finite Basis Physics-Informed Neural Networks (FBPINNs) | Moseley, Markham, Nissen-Meyer | 2021 | [arXiv:2107.07871](https://arxiv.org/abs/2107.07871) | Scalable domain decomposition using learned basis functions; each subdomain network learns a localized basis, summed for the global solution. |

### 2.7 Optimization methods and second-order approaches

| # | Title | Authors | Year | Link | Contribution |
|---|-------|---------|------|------|-------------|
| 63 | Gradient-enhanced physics-informed neural networks for forward and inverse PDE problems | Yu, Lu, Meng, Karniadakis | 2022 | [DOI:10.1016/j.cma.2022.114823](https://doi.org/10.1016/j.cma.2022.114823) | gPINNs embed PDE residual gradients as additional constraints, improving accuracy when combined with adaptive refinement. |
| 64 | Gradient Alignment in Physics-informed Neural Networks: A Second-Order Optimization Perspective | Wang, Bhartari, Li, Perdikaris | 2025 | [arXiv:2502.00604](https://arxiv.org/abs/2502.00604) | Second-order optimization aligning gradients from different loss components; shows curvature information is critical for efficient PINN training. |
| 65 | Critical investigation of failure modes in physics-informed neural networks | Basir, Senocak | 2022 | — | Explored Augmented Lagrangian Method (ALM) as iterative alternative to penalty-based approaches for constraint satisfaction. |
| 66 | Parallel Physics-Informed Neural Networks via Domain Decomposition | Shukla, Jagtap, Karniadakis | 2021 | [arXiv:2104.10013](https://arxiv.org/abs/2104.10013) | Distributed MPI+X parallel framework for cPINNs/XPINNs with weak and strong scaling demonstrations. |
| 67 | When Do Extended Physics-Informed Neural Networks (XPINNs) Improve Generalization? | Hu, Jagtap, Karniadakis, Kawaguchi | 2022 | [arXiv:2109.09444](https://arxiv.org/abs/2109.09444) | First theoretical analysis of XPINN generalization, revealing learnability vs. data-per-subdomain tradeoff. |
| 68 | Meta-learning PINN loss functions | Psaros, Kawaguchi, Karniadakis | 2021 | [arXiv:2107.05544](https://arxiv.org/abs/2107.05544) | Meta-learning approach to automatically discover optimal loss function formulations for PINNs. |

---

## Section 3: Identified research gaps

Based on systematic analysis of the ~65 papers above and the trajectories of recent work, the following **8 concrete, under-explored problems** represent viable targets for novel research contributions.

### Gap 1: Robust training for coupled multi-physics and multi-scale systems

Almost all PINN training advances (causal weighting, NTK balancing, adaptive sampling) have been validated on single-physics, single-scale benchmarks — typically Burgers, advection-diffusion, or simple Navier-Stokes. **Coupled multi-physics problems** (fluid-structure interaction, thermo-mechanical coupling, reactive transport with phase change) introduce loss terms from fundamentally different physics with different characteristic scales, stiffnesses, and convergence behaviors. No existing loss balancing method has been rigorously tested or theoretically analyzed for multi-physics coupling, and it remains unclear whether NTK-guided weighting even remains valid when the PDE system mixes elliptic, parabolic, and hyperbolic character. A systematic framework for automatically handling multi-physics loss hierarchies is missing.

### Gap 2: NTK theory and training dynamics for nonlinear PDEs

The NeurIPS 2024 paper by (multiple authors) demonstrated that **NTK theory fundamentally breaks down for nonlinear PDEs** — the kernel is random at initialization, evolves during training, and the Hessian does not vanish even at infinite width. Yet virtually all existing PINN training diagnostics and adaptive algorithms (Wang et al.'s NTK weighting, eigenvalue-based scheduling) are built on linear NTK assumptions. Developing a rigorous theoretical framework for PINN training dynamics in the nonlinear regime — potentially using mean-field theory, dynamical systems perspectives, or feature-learning NTK extensions — is a major open theoretical problem with direct practical implications.

### Gap 3: Automated hyperparameter and architecture selection

PINNs remain notoriously sensitive to hyperparameter choices: network depth/width, activation functions, loss weights, optimizer schedules, collocation point density, and domain decomposition granularity. The Expert's Guide (Wang et al. 2023) helps but still requires significant practitioner expertise. **Auto-PINN** (from the awesome-pinn repo) made an initial attempt, but a general-purpose, efficient neural architecture search and hyperparameter optimization framework that accounts for PDE-specific structure (e.g., equation type, domain geometry, boundary condition complexity) does not yet exist. This gap prevents non-expert adoption and reproducibility across problems.

### Gap 4: Long-time integration and chaotic dynamics beyond causal training

Wang et al.'s causal training (2024) was a breakthrough for time-dependent PDEs, but long-time integration of chaotic or turbulent systems (e.g., beyond ~10 Lyapunov times) remains essentially unsolved. Current PINNs accumulate errors that grow exponentially. **Hybrid approaches** combining PINNs with time-stepping (sequential, overlapping windows) help but sacrifice the mesh-free elegance. The community lacks principled methods for controlling long-horizon error accumulation — for instance, integrating shadowing-based trajectory correction, symplectic structure preservation for Hamiltonian systems, or attractor-aware training objectives that target statistical rather than pointwise accuracy.

### Gap 5: Rigorous a posteriori error estimation and certification

Traditional numerical methods (FEM, FVM) have well-established **a posteriori error estimators** and convergence certificates. PINNs have essentially none. The PDE residual is used as a proxy for error, but the relationship between residual magnitude and true solution error depends on PDE properties (coercivity, inf-sup stability) that are rarely verified in PINN contexts. Developing mathematically rigorous, computable error bounds — even for restricted PDE classes — would be transformative for engineering adoption. Related to this, there are no established methods for certifying that a PINN solution satisfies safety-critical constraints (e.g., maximum stress bounds in structural problems).

### Gap 6: Efficient handling of complex 3D industrial geometries

The vast majority of PINN demonstrations remain 2D or use simple 3D geometries (cubes, spheres, cylinders). **Real industrial geometries** — turbine blades, cardiovascular networks, chip-scale microelectronics — involve complex boundaries, thin features, and multi-connected domains where uniform collocation is wildly inefficient. Geometry-aware collocation strategies, implicit boundary representations (SDFs, R-functions), and adaptive refinement near geometric features are individually studied but not integrated into a cohesive framework. The recent NVIDIA Modulus platform addresses some of these issues practically, but principled methods for geometry-adaptive PINN training remain underdeveloped.

### Gap 7: Bridging PINNs with legacy numerical solvers in hybrid workflows

Engineering practice relies on decades of validated FEM/FVM infrastructure. PINNs could complement rather than replace these solvers — as preconditioners, coarse-grid correctors, surrogate boundary-condition generators, or sub-grid models — but **systematic hybrid integration frameworks** are scarce. Domain decomposition methods (cPINNs, XPINNs) decompose by subdomain but still use PINNs everywhere; true hybrid methods where PINNs handle regions of sparse data or unknown physics while classical solvers handle well-resolved regions would be more practical. The interface conditions, error propagation, and stability guarantees for such hybrid workflows are largely unexplored.

### Gap 8: Transfer learning and generalization across PDE families

Each new PDE instance typically requires training a PINN from scratch. While some meta-learning work exists (Psaros et al. 2021; Penwarden et al. 2021), **systematic transfer learning** across related PDE families (e.g., different Reynolds numbers, varying material properties, changing geometries) remains inefficient. Foundation-model-style pretraining for PDE solvers — learning transferable representations of solution structure across a distribution of problems — could dramatically reduce per-problem training cost. The intersection of PINNs with in-context learning and large pretrained models for PDEs is nascent and represents a high-impact direction.

---

*This review covers the PINN field from its 1998 precursors through early 2026, drawing from arXiv, major journals (JCP, CMAME, SIAM Review, Nature Reviews Physics, Science), top ML venues (NeurIPS, ICML, ICLR), and curated GitHub repositories (idrl-lab/PINNpapers, erfanhamdi/awesome-pinn, Event-AHU/PINN_Paper_List). Citation counts are approximate as of March 2026.*
