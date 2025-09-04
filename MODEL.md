# Bayesian Audio-Visual Localization with Multi-Level Visual Noise (`bav_sampler_multi.py`)

> **Scope:** This document explains the **multi-level** BAV model implemented in `bav_sampler_multi.py`.  
> It is **standalone** and targets a reader who is new to the codebase but familiar with basic probability and linear-Gaussian models.

## What this module implements (high level)

This module implements a **Bayesian audio-visual (AV) localization** model with **causal inference**, in which the **visual sensory noise** can take one of **three discrete levels** on each trial:

- **Per-trial visual noise level:** `V_levels ∈ {0,1,2}` → selects one of \(\sigma*{V,\text{low}}, \sigma*{V,\text{med}}, \sigma\_{V,\text{high}}\).
- **Auditory sensory noise** \(\sigma_A\) is constant across trials.
- **Gaussian spatial prior** over the latent source \(s\): \(s \sim \mathcal{N}(\mu, \sigma_s^2)\) with **\(\mu=0\)** fixed in this implementation.
- **Causal inference** via **model averaging** between:
  - \(C{=}1\): **common source** for vision and audition,
  - \(C{=}2\): **independent sources** (but sharing the same Gaussian spatial prior for each modality).
- **Motor noise** \(\sigma_m\) on the reported response.
- **Auditory rescaling**: the **noisy auditory observation** is rescaled \( \tilde{x}\_A = \rho\, x_A\) in the **generative** step (so the generative variance scales by \(\rho^2\)); for **inference**, the covariance is **not** rescaled (the NLL uses \(\sigma_A\), not \(\rho\sigma_A\)).
- **Lapse process**: with small probability (fixed to **0.02**), responses are drawn **uniformly** from \([-45^\circ, 45^\circ]\).

Two core capabilities are provided:

1. **Likelihood evaluation** using **separable 2D Gauss–Hermite quadrature** over the latent measurements \((x_V, x_A)\), yielding a summed **negative log-likelihood (NLL)** across trials.
2. **Sampling synthetic responses** from the full generative model: stimuli \(\to\) noisy measurements \(\to\) causal inference \(\to\) motor noise, with optional lapses.

A convenience **sampler class** (`BavSampler`) generates batched datasets (context/buffer/target) for learning experiments, with 4-feature inputs that include the per-trial **visual noise level**.

---

## Public APIs (actual signatures)

```python
def nll_bav_constant_gaussian(
    RHO_A: torch.Tensor,
    theta: torch.Tensor,
    R: torch.Tensor,
    S_V: torch.Tensor,
    S_A: torch.Tensor,
    response_types: torch.Tensor,
    V_levels: torch.Tensor,
    *,
    gh_deg: int = 51,
    chunk_size: Optional[int] = None,
) -> torch.Tensor
```

```python
def sample_bav_responses(
    RHO_A: torch.Tensor,
    theta: torch.Tensor,
    S_V: torch.Tensor,
    S_A: torch.Tensor,
    response_types: torch.Tensor,
    V_levels: torch.Tensor,
    *,
    N: int = 1,
) -> torch.Tensor  # (N, T)
```

### Random-trial convenience wrapper

```python
def sample_bav_responses_random_trials(
    RHO_A: torch.Tensor,
    theta: torch.Tensor,
    *,
    N: int = 1,
    num_points: int = 98,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
# Returns: (S_V, S_A, response_types, V_levels, R_sim)
```

### Sampler class

```python
class BavSampler:
    THETA_DIM = 7
    def generate_batch(... ) -> DataAttr: ...
    def generate_test_batch(... ) -> DataAttr: ...
```

- **Inputs/features**: `x = (response_type, V_level, S_A, S_V)`
- **Targets**: sampled responses `y`
- **θ sampling**: 7-D **truncated Gaussian** priors in the unconstrained space (see below).

---

## Variables and trial inputs

For each trial $t$:

- `S_V[t]` — true **visual** location (degrees)
- `S_A[t]` — true **auditory** location (degrees)
- `response_types[t] ∈ {0,1}` — `0` for **BV** (visual report), `1` for **BA** (auditory report)
- `V_levels[t] ∈ {0,1,2}` — selects $\sigma_{V,\text{low/med/high}}$
- `R[t]` — observed response (degrees), used in NLL

**Auditory rescaling**: the internal auditory measurement is centered at $\rho \, S_A$.
**Use** `RHO_A=4/3` unless you have a task-specific mapping.

---

## Parameter vector $\theta$ (unconstrained → transformed)

This implementation supports a **7-parameter** vector (new layout) and a **5-parameter** **backward-compatible** layout:

### New layout (len = 7)

$$
\theta =
\big[
\log \sigma_{V,\text{low}},\;
\log \sigma_{V,\text{med}},\;
\log \sigma_{V,\text{high}},\;
\log \sigma_A,\;
\log \sigma_s,\;
\log \sigma_m,\;
\operatorname{logit}(p_{\text{same}})
\big]
$$

- Transforms:

  - $\sigma_* = \exp(\cdot)$
  - $p_{\text{same}} = \sigma(\cdot)$ (sigmoid)

- **Fixed** constants:

  - Lapse probability $= 0.02$
  - Prior mean $\mu = 0$

### Backward compatibility (len = 5)

$$
\theta =
\big[
\log \sigma_V,\;
\log \sigma_A,\;
\log \sigma_s,\;
\log \sigma_m,\;
\operatorname{logit}(p_{\text{same}})
\big]
$$

- The **single** $\sigma_V$ is **reused** for all three visual levels:
  $\sigma_{V,\text{low}} = \sigma_{V,\text{med}} = \sigma_{V,\text{high}} = \sigma_V$.

> If you want **lapse** or **$\mu$** to be free parameters, adapt `_unpack_theta` accordingly.

---

## Generative model (per trial)

### Sensory measurements

**Generative (sampling):**

$$
x_V \sim \mathcal{N}\big(S_V, \sigma_{V,\ell}^2\big),\quad
\tilde{x}_A = \rho\, x_A,\ \ x_A \sim \mathcal{N}\big(S_A, \sigma_A^2\big)
$$

so that

$$
\tilde{x}_A \sim \mathcal{N}\big(\rho S_A, (\rho \sigma_A)^2\big).
$$

where $\ell = \text{V\_levels}[t] \in \{0,1,2\}$ selects the visual noise level.

**Inference (used by NLL and posterior computations):** treat the rescaled observation as

$$
\tilde{x}_A \sim \mathcal{N}\big(\rho S_A, \sigma_A^2\big),
$$

i.e., **do not** scale the covariance in the inference model.

### Causal structures

- **Common source** $C{=}1$: both modalities observe the **same** latent source $s$.
- **Independent sources** $C{=}2$: each modality observes its **own** source, with the **same** Gaussian prior.

The spatial prior is $s \sim \mathcal{N}(0, \sigma_s^2)$. Under $C{=}1$, $(x_V, x_A)$ is bivariate Gaussian with covariance

$$
\Sigma_{C=1} =
\begin{bmatrix}
\sigma_{V,\ell}^2 + \sigma_s^2 & \sigma_s^2 \\
\sigma_s^2 & \sigma_A^2 + \sigma_s^2
\end{bmatrix}.
$$

Under $C{=}2$, the modalities are conditionally independent given their own sources, which are themselves drawn from the **same** prior, giving **marginal** variances $\sigma_{V,\ell}^2+\sigma_s^2$ and $\sigma_A^2+\sigma_s^2$ for $x_V$ and $x_A$, respectively.

### Posterior over causal structure

Let $z_V = x_V - 0$ and $z_A = x_A - 0$ (prior mean $\mu=0$). Denote the usual bivariate Gaussian normalizer and quadratic forms (computed in log-domain in code). The posterior is

$$
P(C{=}1 \mid x) \;=\;
\frac{p_{\text{same}}\, p(x \mid C{=}1)}
{p_{\text{same}}\, p(x \mid C{=}1) + (1-p_{\text{same}})\, p(x \mid C{=}2)}.
$$

### Posterior means for the report

- **Under $C{=}1$** (shared source):

$$
\hat{s}_{C=1} \;=\;
\frac{\tau_V x_V + \tau_A x_A + \tau_s \mu}{\tau_V + \tau_A + \tau_s},
\quad \tau_* := \sigma_*^{-2}.
$$

- **Under $C{=}2$** (report-dependent):

  - **BV** (visual report): $\hat{s}_{C=2,V} = \frac{\tau_V x_V + \tau_s \mu}{\tau_V + \tau_s}$
  - **BA** (auditory report): $\hat{s}_{C=2,A} = \frac{\tau_A x_A + \tau_s \mu}{\tau_A + \tau_s}$

- **Model-averaged estimate**:

$$
\hat{s} \;=\; P(C{=}1\mid x)\,\hat{s}_{C=1} + \big(1-P(C{=}1\mid x)\big)\,\hat{s}_{C=2}.
$$

### Response model

$$
R \sim \mathcal{N}\!\big(\hat{s}, \sigma_m^2\big)
\quad\text{with lapse mixture:}\quad
p(R) = (1-\text{lapse})\cdot \mathcal{N}(\hat{s},\sigma_m^2) \;+\; \text{lapse}\cdot \mathcal{U}[-45,45].
$$

---

## NLL via Gauss–Hermite quadrature

The NLL integrates over the **latent measurements** $(x_V,x_A)$ using **separable Gauss–Hermite (GH) quadrature**:

- Change of variables: $x = \text{mean} + \sqrt{2}\,\sigma\,y$ with $y$ at GH nodes.
- Nodes/weights from NumPy’s physicists’ Hermite (`np.polynomial.hermite.hermgauss`).
- Joint GH weights are formed as an **outer product** and normalized by $1/\pi$, consistent with the 2D Gaussian expectation:

  $$
  \text{weight\_mat} = \frac{w_V \otimes w_A}{\pi}.
  $$

### Multi-level handling (key idea)

Trials are **partitioned** by `V_levels`. For each level $\ell$:

1. Select indices $I_\ell = \{t:\text{V\_levels}[t]=\ell\}$.
2. Use the corresponding $\sigma_{V,\ell}$ to build:

   - variances/precisions,
   - $C{=}1$ and $C{=}2$ log-normalizers,
   - **level-specific** GH offsets for vision: $\text{rel\_V} = \sigma_{V,\ell}\sqrt{2}\, \text{nodes}_V$.

3. Reuse the **auditory** GH offsets once: $\text{rel\_A} = \sigma_A\sqrt{2}\,\text{nodes}_A$.
4. Call a vectorized per-chunk function on the subset to accumulate the NLL.

This keeps memory bounded and avoids recomputing shared terms.

### Performance knobs

- `gh_deg` — number of GH nodes per dimension (**51** is accurate but costlier).
- `chunk_size` — processes trials in blocks to limit peak memory.

---

## Simulation (sampling synthetic responses)

`sample_bav_responses(...)` draws from the generative model:

1. Build **per-trial** visual noise:
   $\sigma_{V,\text{trial}} = [\sigma_{V,\text{low}}, \sigma_{V,\text{med}}, \sigma_{V,\text{high}}][\text{V\_levels}]$.
2. Sample measurements:

   $$
   x_V = S_V + \sigma_{V,\text{trial}}\,\varepsilon_V,\quad
   x_A = \rho\big(S_A + \sigma_A\,\varepsilon_A\big),\quad \varepsilon\sim \mathcal{N}(0,1).
   $$

3. Compute $P(C{=}1\mid x)$, the report-dependent $\hat{s}_{C=2}$, and $\hat{s}$.
4. Add motor noise $\sigma_m$. With probability `lapse=0.02`, draw a uniform response in $[-45,45]$.

The wrapper `sample_bav_responses_random_trials(...)` first **generates stimuli** and `V_levels`, then calls the sampler and returns everything needed for analysis and plotting.

---

## Random-trial generation

`_sample_inputs(device, num_points, dtype)` draws:

- $S_A$ from the discrete set $\{-15,-10,-5,0,5,10,15\}$,
- With prob. $0.5$, set $S_V = S_A$; else $S_V \sim \mathcal{U}(-20,20)$,
- `response_types ~ Bernoulli(0.5)` with values $0$ (BV) or $1$ (BA),
- `V_levels ~ Uniform{0,1,2}`.

**Wrapper output**:

```text
S_V: (num_points,), S_A: (num_points,),
response_types: (num_points,), V_levels: (num_points,),
R_sim: (N, num_points)
```

---

## `BavSampler` convenience class

- **Purpose:** create batched datasets $(\text{context}, \text{buffer}, \text{target})$ for meta-learning or supervised training.

- **θ sampling (unconstrained, len=7):** **truncated Gaussian** priors (unit variance) with means:

  - $\mathbb{E}[\log \sigma_{V,\text{low}}]=0.00$
  - $\mathbb{E}[\log \sigma_{V,\text{med}}]=0.75$
  - $\mathbb{E}[\log \sigma_{V,\text{high}}]=1.50$
  - $\mathbb{E}[\log \sigma_A]=0.75$
  - $\mathbb{E}[\log \sigma_s]=0.00$
  - $\mathbb{E}[\log \sigma_m]=0.00$
  - $\mathbb{E}[\operatorname{logit}(p_{\text{same}})]=0.00$

  Each component is **truncated to $[-2, +2]$** and **resampled** until within bounds.
  This avoids extreme scales that can destabilize GH integration while remaining weakly informative.

- **Features and targets:**

  - $x = (\text{response\_type},\; \text{V\_level},\; S_A,\; S_V)$
  - $y =$ sampled responses

- **Splits:** randomized permutation into context, buffer, target. If `num_context == 0`, a **dummy** single-row context with features $[2.0, 0.0, 0.0, 0.0]$ and target $[0.0]$ is inserted (shapes preserved).

- **API:**

  - `generate_batch(batch_size, num_context=None, num_buffer=50, num_target=50, ...) -> DataAttr`
  - `generate_test_batch(batch_size, num_target=400) -> DataAttr`

---

## Usage examples

### Evaluate NLL on your own stimuli

```python
import torch
from bav_sampler_multi import nll_bav_constant_gaussian

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

# Build θ (7-dim, unconstrained)
theta = torch.tensor([
    0.0,   # log σV_low
    0.75,  # log σV_med
    1.5,   # log σV_high
    0.75,  # log σA
    0.0,   # log σs
    0.0,   # log σm
    0.0,   # logit(p_same) ~ 0.5
], device=device, dtype=dtype)

# Stimuli and trial types
T = 200
S_A = torch.linspace(-15, 15, T, device=device, dtype=dtype)
S_V = S_A.clone()
response_types = torch.randint(0, 2, (T,), device=device)
V_levels = torch.randint(0, 3, (T,), device=device)  # 0/1/2
R_true = torch.zeros(T, device=device, dtype=dtype)   # placeholder responses

rho = torch.tensor(4.0/3.0, device=device, dtype=dtype)

nll = nll_bav_constant_gaussian(
    rho, theta, R_true, S_V, S_A, response_types, V_levels, gh_deg=51, chunk_size=256
)
print("NLL:", float(nll))
```

### Simulate responses with random trials

```python
import torch
from bav_sampler_multi import sample_bav_responses_random_trials

rho = torch.tensor(4.0/3.0)
theta = torch.tensor([0.0, 0.75, 1.5, 0.75, 0.0, 0.0, 0.0])  # unconstrained

S_V, S_A, rt, V_levels, R_sim = sample_bav_responses_random_trials(
    rho, theta, N=2, num_points=98, device=torch.device("cpu")
)

print(S_V.shape, S_A.shape, rt.shape, V_levels.shape, R_sim.shape)
# -> torch.Size([98]) ... torch.Size([2, 98])
```

---

## Design choices & gotchas

1. **Per-trial visual noise**: handled by **partitioning trials** into 3 subsets; each subset reuses shared GH state but has its own visual offsets and constants.
2. **API ordering**: `RHO_A` (the rescaling factor) is the **first** argument for all public APIs.
3. **Units / ranges**: Lapse assumes responses in $[-45^\circ, 45^\circ]$. If your task differs, adjust the uniform density accordingly.
4. **Numerical stability**:

   - Gauss–Hermite degree: reduce `gh_deg` for speed, increase for accuracy.
   - Use `chunk_size` to bound memory on large `T`.
   - Internals use log-domain computations and add a small $1\mathrm{e}{-12}$ before `log`.

5. **Back-compat**: If `theta` has length 5, all three $\sigma_{V,\ell}$ reuse the same $\sigma_V$; results match the constant-noise model when levels are equal.

---

## How the code maps to the math

- `_unpack_theta(...)` — transforms the unconstrained `theta` into
  $(\sigma_{V,\text{low}}, \sigma_{V,\text{med}}, \sigma_{V,\text{high}}, \sigma_A, \sigma_s, \sigma_m, \text{lapse}, p_{\text{same}}, \mu)$.
- `_gauss_hermite_tensor(...)` — returns GH nodes/weights; `rel_V` / `rel_A` implement $x = \text{mean} + \sqrt{2}\,\sigma\,y$.
- `nll_bav_constant_gaussian(...)` — orchestrates GH integration; **loops over levels**, computes per-level constants, and accumulates the NLL via `_chunk_nll(...)`.
- `_chunk_nll(...)` — vectorized inner loop:

  - builds the $(x_V,x_A)$ GH grids for the current trials,
  - computes $P(C{=}1\mid x)$, posterior means, model-averaged $\hat{s}$,
  - integrates the motor-noise likelihood and mixes in the lapse,
  - returns the summed negative log likelihood for the chunk.

- `sample_bav_responses(...)` — draws measurements with **per-trial** $\sigma_{V,\text{trial}}$, does causal inference, adds motor noise and lapses.
- `BavSampler` — samples $\theta$, random trials, and assembles features/targets with appropriate splits.

---

## Equivalence checks and sanity tests

- If $\sigma_{V,\text{low}}=\sigma_{V,\text{med}}=\sigma_{V,\text{high}}$ and all `V_levels==0`, the multi-level model **reduces** to the constant-noise model.
- Shapes:

  - NLL returns a scalar tensor.
  - Sampler returns $(N,T)$ responses.
  - Random-trial wrapper returns `(S_V, S_A, response_types, V_levels, R_sim)` with expected shapes and dtypes.

- Finite checks: sampled responses are finite; GH integration should not produce `NaN` with reasonable $\theta$ scales.

---

## Practical guidance

- **Fitting data**: call
  `nll_bav_constant_gaussian(RHO_A, theta, R, S_V, S_A, response_types, V_levels, ...)`.
- **Simulating data**: use
  `sample_bav_responses(RHO_A, theta, S_V, S_A, response_types, V_levels, N=...)`
  or `sample_bav_responses_random_trials(...)` to get everything in one call.
- **Performance**: lower `gh_deg` (e.g., 21 or 31) for faster iterations; set `chunk_size` to keep peak memory in check.
- **Parameter ranges**: the sampler’s **truncated priors** help avoid extreme $\sigma$ values. When optimizing, consider priors or soft bounds on the unconstrained parameters.

---

## Notation quick reference

- $S_V, S_A$: true visual/auditory stimulus locations (deg)
- $x_V, x_A$: noisy sensory measurements
- $\rho$: auditory rescaling factor (default $4/3$)
- $\sigma_{V,\ell}, \sigma_A$: sensory noise std devs
- $\sigma_s$: prior std dev; $\mu=0$ (fixed)
- $\sigma_m$: motor noise std dev
- $p_{\text{same}}$: prior probability of common cause
- $\text{lapse}=0.02$: fixed lapse probability; uniform responses in $[-45,45]$
- $C \in \{1,2\}$: causal structure (common vs independent)
- $\hat{s}$: model-averaged estimate used to generate/score responses
