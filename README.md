# Evaluation of REF_CRN_UNet on couples {clean, mvdr_out}

**Dr. Stéphane Dedieu**  
Applied Mathematics | Digital Signal Processing | ML  
December 2026  

<a href="https://www.linkedin.com/in/sdedieu/">
  <img src="https://upload.wikimedia.org/wikipedia/commons/c/ca/LinkedIn_logo_initials.png" alt="LinkedIn" width="30" height="30">
</a>

<br><br><br><br>


Reference evaluation suite for `REF_CRN_UNet` operating on aligned `{clean, mvdr_out}` pairs (post-MVDR speech enhancement, 16 kHz, 150 Hz high-pass pre-conditioned).

This evaluation is the continuation of the project [KEMAR-VR_Headset_Acoustic_Beamforming_with_Mesh2HRTF](https://github.com/DrStef/KEMAR-VR_Headset_Acoustic_Beamforming_with_Mesh2HRTF/blob/main/README.md), where we develop a BEM model of the KEMAR + VR Headset equipped with a linear endfire microphone array. From that model, we extract both **MVDR** and **LCMV** (source-nulling) filters, which drive the second part of the project: [3DAuralization_Kemar_VRHeadset_mics1234_v001](https://github.com/DrStef/3DAuralization_Kemar_VRHeadset_mics1234_v001), a speech + restaurant ambiance demo evaluating MVDR and a pseudo-GSC Wiener post-filter, complete with a demo video and **PESQ**, **STOI**, and **WER** results.

This repository is the logical next step: we generate a dataset of 1-second `{clean, mvdr_out}` segments and replace the pseudo-GSC post-filter with a `REF_CRN_UNet` denoiser operating on `{clean, mvdr_out}` pairs. An extension to `{clean, mvdr_out, lcmv_out}` triplets, introducing a noise reference directly into the network, is planned.

## Ref_CRN_UNet

`REF_CRN_UNet` is an **external reference denoiser—not developed by us or in this repository**. We include it strictly as a learned post-processing baseline to benchmark against our beamforming and classical post-filtering chain (`MVDR`, pseudo-GSC `Wiener` / `Ephraim-Malah`, and `TSNR-HRNR`) on aligned `{clean, mvdr_out}` pairs (and, in planned extensions, `{clean, mvdr_out, lcmv_out}` triplets).

Conceptually, the model sits in the **Convolutional Recurrent Network (CRN) + U-Net** family for time-frequency speech enhancement:
- **Encoder–decoder with skip connections:** extracts local spectral-temporal features while preserving fine harmonic and transient detail across layers.
- **Recurrent bottleneck:** models longer-range temporal context across frames so non-stationary residual noise is tracked more consistently than with frame-local masking alone.
- **Role in this benchmark:** acts as a fixed external reference point (exact checkpoint provenance, training data, and internal mask/mapping convention should be pinned in the evaluation config rather than inferred from our `SimpleUNet` experiments).

### References (Underlying CRN Family)
No standalone public publication matching the exact `REF_CRN_UNet` identifier was verified in public search results; treat `REF_CRN_UNet` as an internal/harness reference label and cite the foundational CRN literature for the architectural lineage:
- K. Tan and D. L. Wang, *"A Convolutional Recurrent Neural Network for Real-Time Speech Enhancement,"* *Proc. Interspeech*, pp. 3229–3233, 2018.
- K. Tan and D. L. Wang, *"Learning Complex Spectral Mapping with Gated Convolutional Recurrent Networks for Monaural Speech Enhancement,"* *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 28, pp. 380–390, 2020.

## Scope
- Inputs: spatially filtered `mvdr_out` paired with time-aligned `clean` reference (`lag` verified per array; `NoiseChannel` locked to `SpeechChannel` when GSC post-filters are compared).
- Baselines: `mic1`, `MVDR`, pseudo-GSC (`Wiener`, `Ephraim-Malah`), `TSNR-HRNR`, and `REF_CRN_UNet`.
- Metrics: PESQ / STOI (when reference alignment holds), WER via `jiwer` with text normalization and fixed ASR model.

## Reference Setup Example: KEMAR + VR Headset (`array 1234`)
- **Array:** 4-channel microphone array `1234` mounted on KEMAR + VR Headset.
- **Signal chain:** `array 1234` mixtures → `MVDR` (`mvdr_out`) → optional pseudo-GSC post-filters (`Wiener`, `Ephraim-Malah`) → `REF_CRN_UNet` evaluated on aligned `{clean, mvdr_out}` pairs.
- **Pre-conditioning:** 150 Hz high-pass filter, verified sample-rate/length alignment, and fixed ASR/normalization protocol (`jiwer`).

## Data generation

### BEM Model and Results

The acoustic transfer functions used to synthesize the `{clean, mvdr_out, lcmv_out}` dataset come from our BEM model of the **KEMAR + VR Headset** equipped with the **1234 linear end-fire microphone array**. The full BEM model and simulation results (covering mics1234 as well as the OD/OG right/left ear references) are stored on Google Drive and will be made publicly accessible.

For lightweight and immediate reproducibility without downloading the full simulation archive, the required transfer-function assets can be loaded directly from GitHub:

- **H matrix (Sphere → mics1234)**: acoustic transfer functions mapping the source sphere to the 4-channel mics1234 array, used to build the mixtures and compute the MVDR and LCMV filters.
- **OD, OG → mics1234 transfer functions**: right-ear (OD) and left-ear (OG) to array 1234 transfer functions for reference alignment and binaural comparison.

### Theory

A detailed description of the MVDR / LCMV filters, the WNG constraint, the Gram-Schmidt orthogonalization, and the pseudo-GSC is available in the [Appendix](Appendix_Beamforming.md).

#### Beamforming Filters

Two sets of frequency-domain filters (257 bins, 0–8 kHz) are provided:

- **`mvdr_257`**: MVDR beamformer steered toward the speech source located at 1 m in front of the head.
- **`lcmv_orth_257`**: LCMV beamformer with a spatial null in the speech direction. Preliminary tests indicate that applying a **Gram-Schmidt orthogonalization** to the LCMV constraint improves the quality of the noise reference (reduced speech leakage) and is therefore used in the released filters.

<table>
  <tr>
    <td align="center"><b>MVDR beampatterns</b></td>
    <td align="center"><b>LCMV beampatterns</b></td>
  </tr>
  <tr>
    <td align="center"><img src="/pictures/KemarVR_mvdr1000Hz_3D_mics1234.png" width="280" /></td>
    <td align="center"><img src="/pictures/KemarVR_lcmv_orth_1000Hz_3D_mics1234.png" width="280" /></td>
  </tr>
  <tr>
    <td align="center">1000 Hz</td>
    <td align="center">1000 Hz</td>
  </tr>
  <tr>
    <td align="center"><img src="/pictures/KemarVR_mvdr4000Hz_3D_mics1234.png" width="280" /></td>
    <td align="center"><img src="/pictures/KemarVR_lcmv_orth_4000Hz_3D_mics1234.png" width="280" /></td>
  </tr>
  <tr>
    <td align="center">4000 Hz</td>
    <td align="center">4000 Hz</td>
  </tr>
  <tr>
    <td align="center"><small>MVDR beamformer steered toward the speech source at 1 m</small></td>
    <td align="center"><small>LCMV beamformer with spatial null in the speech direction<br>(Gram-Schmidt orthogonalized)</small></td>
  </tr>
</table>


#### Training Data (1-second frames)

For UNet training we release:

- **Couples**: `{clean_mic1, mvdr_out}` (1-second frames) — used for the reference CRN / UNet.
- **Triplets** (optional): `{clean_mic1, mvdr_out, lcmv_out}` — for experiments with a 3-channel UNet that additionally exploits the LCMV noise channel.

#### Evaluation Data (30-second clips)

We also save **120 × 30-second audio clips** containing:

- `clean_mic1`
- `mixture_mic1`
- `mvdr_out`
- `lcmv_out`

These long segments are intended for objective evaluation (PESQ, SI-SDR, STOI, WER) and for direct comparison against a deterministic **pseudo-GSC** that uses the LCMV noise channel as a noise reference.

#### Noise Sources

The background noise mixtures are built from two public sources:

- Binaural recordings from **Freesound** (diverse real-world ambient scenes).
- Reference binaural recordings from **ETSI TS 103 224** (industry-standard acoustic test backgrounds such as `Cafeteria_bin.wav`, `Crossroadnoise_bin.wav`, `Pub_bin.wav`, and `Airport_Binaural.wav`).

#### Free-Field Scope and Caveat

Because our BEM acoustic model of the KEMAR + VR Headset is computed in free field, we intentionally restrict all noise sources to outdoor environments and large open venues. Enclosed or tightly confined spaces (such as car cabins, buses, or trains) introduce strong early reflections and near-field acoustic coupling that are not captured by a free-field transfer-function model. This constraint is an explicit caveat of the current approach: while it guarantees physical consistency during dataset synthesis, generalization to small, reverberant, or semi-enclosed interiors will require dedicated room/cabin acoustic modeling or real-world multi-channel measurements.





















### BEM model and results

The acoustic transfer functions used to synthesize the `{clean, mvdr_out, lcmv_out}` dataset come from our BEM model of the KEMAR + VR Headset equipped with the `1234` linear endfire microphone array. The full BEM model and simulation results (covering `mics1234` as well as the `OD`/`OG` right/left ear references) are stored on Google Drive and will be made publicly accessible.

For lightweight and immediate reproducibility without downloading the full simulation archive, the required transfer-function assets can be loaded directly from GitHub:
- **H matrix (`Sphere → mics1234`):** acoustic transfer functions mapping the source sphere to the 4-channel `mics1234` array, used to build the mixtures and compute the `MVDR` and `LCMV` filters.
- **`OD`, `OG` → `mics1234` transfer functions:** right-ear (`OD`) and left-ear (`OG`) to array `1234` transfer functions for reference alignment and binaural comparison.

### Noise Sources

The background noise mixtures are built from two public sources:
- **Binaural recordings from Freesound** (diverse real-world ambient scenes).
- **Reference binaural recordings from [ETSI TS 103 224](https://docbox.etsi.org/Reference/STQ/TS%20103%20224/Binaural)** (industry-standard acoustic test backgrounds such as `Cafeteria_bin.wav`, `Crossroadnoise_bin.wav`, `Pub_bin.wav`, and `Airport_Binaural.wav`).

**Free-Field Scope and Caveat:**  
Because our BEM acoustic model of the KEMAR + VR Headset is computed in free field, we intentionally restrict all noise sources to **outdoor environments and large open venues**. Enclosed or tightly confined spaces (such as car cabins, buses, or trains) introduce strong early reflections and near-field acoustic coupling that are not captured by a free-field transfer-function model. This constraint is an explicit caveat of the current approach: while it guarantees physical consistency during dataset synthesis, generalization to small, reverberant, or semi-enclosed interiors will require dedicated room/cabin acoustic modeling or real-world multi-channel measurements.

### Important Note on Binaural Projection and Reverberation

Many of the binaural recordings were not captured with microphones inside real ears (some use Tascam X-position or similar setups). Projecting them onto a **KEMAR + VR Headset** therefore introduces a modeling error between a bare head and a head wearing a VR headset. At low frequencies, where acoustic wavelengths are large relative to the headset geometry, the VR headset has a limited impact on the transfer functions (`OD/OG -> mics 1234`), whereas the same pipeline is likely even better suited to an **AR-glasses + HATS** configuration, which we are also exploring.

Regarding the **ETSI TS 103 224** background recordings, the light reverberation naturally present in some of these large-venue captures is treated as an integral part of the acoustic background projected through the BEM model. The method for projecting binaural recordings onto the 4 microphones is included in this notebook. We are also working on a data augmentation method that will be published later.

### Target Speech Modeling (Free-Field & Critical Distance)

The target speech is placed at a close distance of **1 meter** from the listener. In outdoor environments and large open venues, the **critical distance** ($d_c \approx 0.057 \sqrt{V / RT_{60}}$) is typically well beyond 1 m, meaning the direct sound field strongly dominates over the diffuse reverberant field. Modeling the target speech in pure free field (without adding artificial room impulse responses) is therefore physically consistent under these conditions.

For this exact reason, recordings captured inside enclosed spaces, such as **vehicle cabins** or **small conference rooms**—were intentionally excluded. In such confined environments, early reflections from nearby walls and ceilings would strongly color both the target speech and the background noise, violating the free-field assumptions of our current BEM model.


### Mixtures and `mvdr_out`, `lcmv_out`

To construct the dataset, clean speech recordings from **LibriSpeech** (`dev-clean` and `test-clean`) are mixed with the free-field binaural background noises from **Freesound** and **ETSI TS 103 224** using the BEM transfer functions of the KEMAR + VR Headset (`array 1234`). Each mixture is processed through the **MVDR** and **LCMV** (source-nulling) beamformers to produce time-aligned `{clean, mvdr_out, lcmv_out}` streams.

For this reference implementation and benchmark, we extract **5,000 one-second segments** (e.g., **4,000 for training** and **1,000 for validation**). To prevent data leakage, the train/validation split is strictly enforced at the **source-file and speaker level** *before* segmentation—no speaker and no background noise recording appears in both splits. The generation script is fully parameterized, allowing easy scaling to larger datasets (e.g., 30,000–50,000+ segments, or adding `train-clean-100`) when training on dedicated GPU infrastructure.











## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Author Contribution and AI Use Statement

All original ideas, physical modeling, mathematical formulations, architectures, and loss functions in this work were conceived solely by the author. Generative AI tools were used only for text editing and standard boilerplate code. All technical content, experiments, and conclusions were independently verified and remain the sole responsibility of the author.


## Appendix: Robust Beamforming: MVDR, WNG Constraint, LCMV & Pseudo-GSC

### Notation

Throughout this chapter, all quantities are evaluated per frequency bin $f$ (the argument $(f)$ is dropped when unambiguous):

| Symbol | Definition |
| :--- | :--- |
| $M$ | Number of microphones ($M = 29$ for the KEMAR + VR Headset BEM model) |
| $\mathbf{w}(f) \in \mathbb{C}^{M}$ | Complex spatial filter (beamformer) weight vector |
| $\mathbf{d}(\Omega, f) \in \mathbb{C}^{M}$ | Steering vector for direction $\Omega = (\theta, \phi)$ on the unit sphere $S^2$ |
| $\mathbf{d}_0(f),\, \mathbf{d}_{180}(f) \in \mathbb{C}^{M}$ | Steering vectors for the target look direction ($0^\circ$) and rear direction ($180^\circ$) |
| $\mathbf{\Gamma}_{vv}(f) \in \mathbb{C}^{M \times M}$ | Spatial noise covariance matrix (offline / frozen in our front-end) |
| $\mathbf{R}_{xx}(f) \in \mathbb{C}^{M \times M}$ | Instantaneous noisy signal covariance matrix (mentioned only in contrast to $\mathbf{\Gamma}_{vv}$) |
| $\alpha \ge 0$ | Diagonal loading (Tikhonov regularization) parameter |
| $\mathbf{C}(f) \in \mathbb{C}^{M \times K}$ | Constraint matrix whose columns are the $K$ constrained steering vectors |
| $\mathbf{g} \in \mathbb{C}^{K}$ | Desired linear constraint response vector |
| $\mathbf{B}(f) \in \mathbb{C}^{M \times (M-1)}$ | Canonical GSC blocking matrix satisfying $\mathbf{B}^H(f)\mathbf{d}_0(f) = \mathbf{0}$ |

All linear constraints use the uniform convention $\mathbf{d}^H \mathbf{w} = g$ (equivalently $\mathbf{C}^H \mathbf{w} = \mathbf{g}$).

---

### 1. Problem Formulation – Standard MVDR

We seek the optimal beamformer weight vector $\mathbf{w}(f)$ that minimizes the output noise power while enforcing a distortionless response in the look direction $\mathbf{d}_0(f)$:

$$
\min_{\mathbf{w}(f)} \quad \mathbf{w}^H(f)\,\mathbf{\Gamma}_{vv}(f)\,\mathbf{w}(f)
\quad \text{subject to} \quad
\mathbf{d}_0^H(f)\,\mathbf{w}(f) = 1
$$

The closed-form solution is the classic Minimum Variance Distortionless Response (MVDR) beamformer:

$$
\mathbf{w}_{\text{MVDR}}(f) =
\frac{\mathbf{\Gamma}_{vv}^{-1}(f)\,\mathbf{d}_0(f)}
{\mathbf{d}_0^H(f)\,\mathbf{\Gamma}_{vv}^{-1}(f)\,\mathbf{d}_0(f)}
$$

---

### 2. White Noise Gain (WNG) Constraint

In practice, pure MVDR is often overly sensitive to sensor self-noise, calibration errors, and steering-vector mismatches. To guarantee robustness, we impose a **White Noise Gain** constraint:

$$
\text{WNG}(f) = \frac{|\mathbf{d}_0^H(f)\,\mathbf{w}(f)|^2}{\mathbf{w}^H(f)\,\mathbf{w}(f)} \ge \text{WNG}_{\min}
$$

When $\mathbf{d}_0^H(f)\mathbf{w}(f) = 1$, this directly bounds the $\ell_2$-norm of the weight vector: $\|\mathbf{w}(f)\|_2^2 \le \text{WNG}_{\min}^{-1}$.

### Practical Realization – Diagonal Loading

A simple and effective way to enforce the WNG constraint is **diagonal loading** (Tikhonov regularization):

$$
\mathbf{w}_{\text{MVDR}}(f, \alpha) =
\frac{\bigl(\mathbf{\Gamma}_{vv}(f) + \alpha \mathbf{I}\bigr)^{-1}\mathbf{d}_0(f)}
{\mathbf{d}_0^H(f)\bigl(\mathbf{\Gamma}_{vv}(f) + \alpha \mathbf{I}\bigr)^{-1}\mathbf{d}_0(f)}
$$

* $\alpha = 0 \;\rightarrow\;$ pure MVDR (highest directivity, lowest robustness)
* $\alpha \to \infty \;\rightarrow\;$ Delay-and-Sum (highest robustness, lowest directivity)

Sweeping the loading factor $\alpha$ traces the classic trade-off between Directivity Index (DI) and White Noise Gain (WNG).

---

### 3. Linearly Constrained Minimum Variance (LCMV)

When multiple spatial constraints are required, MVDR generalizes to the **LCMV** beamformer by enforcing:

$$
\mathbf{C}^H(f)\,\mathbf{w}(f) = \mathbf{g}
$$

where $\mathbf{C}(f) = [\mathbf{d}_0(f),\; \mathbf{d}_{180}(f),\; \dots]$ collects the steering vectors of the constrained directions and $\mathbf{g}$ is the desired response vector.

The closed-form LCMV solution is:

$$
\mathbf{w}_{\text{LCMV}}(f) =
\mathbf{\Gamma}_{vv}^{-1}(f)\,\mathbf{C}(f)
\Bigl(\mathbf{C}^H(f)\,\mathbf{\Gamma}_{vv}^{-1}(f)\,\mathbf{C}(f)\Bigr)^{-1}\mathbf{g}
$$

With diagonal loading $\alpha$:

$$
\mathbf{w}_{\text{LCMV}}(f, \alpha) =
\bigl(\mathbf{\Gamma}_{vv}(f) + \alpha\mathbf{I}\bigr)^{-1}\mathbf{C}(f)
\Bigl(\mathbf{C}^H(f)\bigl(\mathbf{\Gamma}_{vv}(f) + \alpha\mathbf{I}\bigr)^{-1}\mathbf{C}(f)\Bigr)^{-1}\mathbf{g}
$$

Typical configurations on the KEMAR + VR Headset array with $\mathbf{C} = [\mathbf{d}_0,\; \mathbf{d}_{180}]$:

* **Look beamformer (rear null):** $\mathbf{g} = [1, 0]^T$ ($\mathbf{d}_0^H\mathbf{w} = 1$, $\mathbf{d}_{180}^H\mathbf{w} = 0$)
* **Noise-reference beamformer:** $\mathbf{g} = [0, 1]^T$ ($\mathbf{d}_0^H\mathbf{w} = 0$, $\mathbf{d}_{180}^H\mathbf{w} = 1$)

---

### 4. Pseudo-GSC Architecture: Fixed Spatial Front-End, Offline $\mathbf{\Gamma}_{vv}$, and Gram–Schmidt Orthogonalization

#### Overview

Our **pseudo-GSC** is a lightweight, deterministic speech-enhancement front-end designed for fixed-geometry arrays where real-time covariance inversion and dynamic interference nulling are intentionally avoided. Rather than implementing a canonical Generalized Sidelobe Canceler (GSC) with a full rank-$(M-1)$ blocking matrix $\mathbf{B}(f)$ and an online adaptive canceller, we pair a **fixed MVDR target branch** ($\mathbf{w}_{\text{MVDR}}$) with a **fixed LCMV noise-reference branch** ($\mathbf{w}_{\text{LCMV}}$), and push all time-varying adaptation downstream into scalar time-frequency gain estimation (Wiener or Ephraim–Malah) or neural post-filtering (`RefCRNUNet`).

In our evaluation pipeline, the time clock remains anchored to `mvdr_out` (with `ALIGN_SHIFT = 42` on `clean` and `mixture`, `-2` samples compensation when a `pseudo_GSC` output is included, and `lcmv_out` kept out of standalone comparisons unless explicitly documented).

#### What We Actually Build vs. a Canonical Blocking Matrix

* **Canonical GSC blocking matrix ($\mathbf{B}$):** In a textbook GSC, $\mathbf{B}(f) \in \mathbb{C}^{M \times (M-1)}$ is a multi-output operator satisfying $\mathbf{B}^H(f)\mathbf{d}_0(f) = \mathbf{0}$, preserving all $M-1$ remaining spatial degrees of freedom for an adaptive noise canceller.
* **Our fixed LCMV branch:** Instead of a multi-channel blocking bank, we use a **frozen single-channel LCMV spatial filter** ($\mathbf{g} = [0, 1]^T$) to produce an approximate noise reference. It does **not** recompute $\mathbf{R}_{xx}(f)$ or $\mathbf{\Gamma}_{vv}(f)$ frame by frame.
* **Practical consequence:** Because there is no online spatial adaptation on the blocking side, the front-end does not perform coherent *null-steering* to track a moving directional interferer. Adaptation lives in the post-filter—tracking a priori ($\xi$) and a posteriori ($\gamma$) SNR across sliding STFT frames—or in `RefCRNUNet`.

#### Frozen $\mathbf{\Gamma}_{vv}$ and Attenuation Across $30^\circ\text{–}330^\circ$

Estimating or freezing the spatial noise covariance $\mathbf{\Gamma}_{vv}(f)$ offline defines a clear engineering trade-off:

1. **No dynamic interference nulling:** A true interference canceller places a narrow, deep spatial null (often $-30$ to $-50\text{ dB}$) on a correlated jammer's angle of arrival. Without real-time $\mathbf{\Gamma}_{vv}(f)$ updates—and under steering/calibration tolerances—we avoid aggressive adaptive nulls that risk target cancellation.
2. **Sector attenuation without steering:** Outside the main look direction (specifically across $30^\circ\text{–}330^\circ$), suppression comes from the fixed array beampattern, constraint geometry, sidelobe behavior, and spectral/neural masking rather than a moving spatial zero.
3. **Why we keep it:** Zero online matrix inversions, predictable latency, strong robustness to minor array mismatches, and no catastrophic speech collapse when the noise field shifts.

#### Gram–Schmidt Orthogonalization in the Null Space of $\mathbf{d}_0$

Because our front-end weights are fixed, we can optionally reinforce orthogonality between the MVDR and LCMV branches offline, **provided we respect the target null constraint** $\mathbf{d}_0^H\mathbf{w}_{\text{LCMV}} = 0$ while $\mathbf{d}_0^H\mathbf{w}_{\text{MVDR}} = 1$.

Naive Gram–Schmidt subtraction of $\mathbf{w}_{\text{MVDR}}$ from $\mathbf{w}_{\text{LCMV}}$ would leak target energy onto $\mathbf{d}_0$ and break the null. Instead, we first project $\mathbf{w}_{\text{MVDR}}$ into the orthogonal complement of $\mathbf{d}_0$:

$$
\mathbf{P}_{\perp}(f) = \mathbf{I} - \frac{\mathbf{d}_0(f)\,\mathbf{d}_0^H(f)}{\|\mathbf{d}_0(f)\|_2^2},
\qquad
\tilde{\mathbf{w}}_{\text{MVDR}}(f) = \mathbf{P}_{\perp}(f)\,\mathbf{w}_{\text{MVDR}}(f)
$$

and then orthogonalize $\mathbf{w}_{\text{LCMV}}$ against $\tilde{\mathbf{w}}_{\text{MVDR}}$:

$$
\mathbf{w}_{\text{LCMV}}^{\text{new}}(f) =
\mathbf{w}_{\text{LCMV}}(f) -
\frac{\tilde{\mathbf{w}}_{\text{MVDR}}^H(f)\,\mathbf{w}_{\text{LCMV}}(f)}
{\|\tilde{\mathbf{w}}_{\text{MVDR}}(f)\|_2^2 + \varepsilon}\,\tilde{\mathbf{w}}_{\text{MVDR}}(f)
$$

This preserves $\mathbf{d}_0^H\mathbf{w}_{\text{LCMV}}^{\text{new}} = 0$ and enforces $\mathbf{w}_{\text{MVDR}}^H\mathbf{w}_{\text{LCMV}}^{\text{new}} = 0$ (up to a small guard $\varepsilon$ where $\|\tilde{\mathbf{w}}_{\text{MVDR}}\|_2^2$ vanishes, typically in high-frequency bins or under heavy diagonal loading), while allowing minor gain variations on secondary directions (such as $180^\circ$) or optional re-normalization afterward. In near-free-field conditions where target leakage into the LCMV branch is already small, this refinement is primarily an A/B check on residual noise correlation and triplet regeneration cost rather than a guaranteed leap.

---
### 5. Directivity Index (DI) on the Sphere

The Directivity Index quantifies how strongly the array concentrates energy in the look direction $\mathbf{d}_0(f)$ relative to an isotropic response.

**Continuous definition** (exact theoretical expression):

$$
\text{DI}(f) = 10\log_{10}\!\left(
\frac{4\pi\,|\mathbf{d}_0^H(f)\,\mathbf{w}(f)|^2}
{\displaystyle\int_{S^2} |\mathbf{d}^H(\Omega, f)\,\mathbf{w}(f)|^2\,d\Omega}
\right)
$$

where the integral is taken over the unit sphere $S^2$ with $d\Omega = \sin\theta\,d\theta\,d\phi$.

**Discrete approximation** on the $N = 2522$-point COMSOL sphere:

$$
\text{DI}(f) \approx 10\log_{10}\!\left(
\frac{N}{\displaystyle\sum_{i=1}^{N} |\mathbf{d}_i^H(f)\,\mathbf{w}(f)|^2}
\right)
$$

or, accounting for the surface-area element $\Delta\Omega$:

$$
\text{DI}(f) \approx 10\log_{10}\!\left(
\frac{4\pi}{\Delta\Omega \displaystyle\sum_{i=1}^{N} |\mathbf{d}_i^H(f)\,\mathbf{w}(f)|^2 \sin\theta_i}
\right)
$$

When the distortionless constraint $\mathbf{d}_0^H(f)\mathbf{w}(f) = 1$ is enforced, the numerator reduces to $4\pi$ (continuous / weighted discrete) or $N$ (uniform discrete).

---

### 6. The Pareto Front

When optimizing two conflicting objectives—Directivity Index (DI) versus White Noise Gain (WNG)—the set of optimal trade-off solutions forms the **Pareto front**:

* Any point on the front is optimal: one metric cannot be improved without degrading the other.
* Points above/left of the front are infeasible.
* Points below/right of the front are suboptimal.

In our implementation, the Pareto front is traced by sweeping the diagonal-loading parameter $\alpha$ and recording the resulting $(\text{DI}(f), \text{WNG}(f))$ pairs.

---

### 7. Summary for the KEMAR + VR Headset Study

| Beamformer | Constraints | Typical Use | Robustness Control |
| :--- | :--- | :--- | :--- |
| MVDR | $\mathbf{d}_0^H\mathbf{w} = 1$ | Maximum directivity | Diagonal loading $\alpha$ |
| MVDR + WNG constraint | $\mathbf{d}_0^H\mathbf{w} = 1$, $\text{WNG} \ge \text{WNG}_{\min}$ | Robust look-direction beam | Swept / sliding $\alpha$ |
| LCMV (look + rear null) | $\mathbf{d}_0^H\mathbf{w} = 1$, $\mathbf{d}_{180}^H\mathbf{w} = 0$ | Look beam with rear null | Fixed or swept $\alpha$ |
| LCMV (noise channel) | $\mathbf{d}_0^H\mathbf{w} = 0$, $\mathbf{d}_{180}^H\mathbf{w} = 1$ | Noise reference / rear lobe | Fixed $\alpha$ (recommended) |

All of the above have been implemented and validated on a 29-microphone KEMAR + VR Headset BEM model (100 Hz – 8000 Hz) with multiple microphone array configurations: 3 to 4 microphones, linear end-fire, planar arrays.  

### 7. Summary for the KEMAR + VR Headset Study

| Beamformer | Constraints | Typical Use | Robustness Control |
| :--- | :--- | :--- | :--- |
| MVDR | `d0^H w = 1` | Maximum directivity | Diagonal loading `α` |
| MVDR + WNG constraint | `d0^H w = 1`, `WNG ≥ WNG_min` | Robust look-direction beam | Swept / sliding `α` |
| LCMV (look + rear null) | `d0^H w = 1`, `d180^H w = 0` | Look beam with rear null | Fixed or swept `α` |
| LCMV (noise channel) | `d0^H w = 0`, `d180^H w = 1` | Noise reference / rear lobe | Fixed `α` (recommended) |

All of the above have been implemented and validated on a 29-microphone KEMAR + VR Headset BEM model (100 Hz – 8000 Hz) with multiple microphone array configurations: 3 to 4 microphones, linear end-fire, planar arrays.






