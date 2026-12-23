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

#### Beamforming Filters

Two sets of frequency-domain filters (257 bins, 0–8 kHz) are provided:

- **`mvdr_257`**: MVDR beamformer steered toward the speech source located at 1 m in front of the head.
- **`lcmv_orth_257`**: LCMV beamformer with a spatial null in the speech direction. Preliminary tests indicate that applying a **Gram-Schmidt orthogonalization** to the LCMV constraint improves the quality of the noise reference (reduced speech leakage) and is therefore used in the released filters.

|  MVDR beampatterns |  LCMV beampatterns |
| --- | --- | 
| ![MVDR](/pictures/KemarVR_mvdr1000Hz_3D_mics1234.png) width="280" | ![LCMV](/pictures/KemarVR_lcmv_orth_1000Hz_3D_mics1234.png width="280") |
| 1000 Hz | 1000 Hz | 
| ![MVDR](/pictures/KemarVR_mvdr4000Hz_3D_mics1234.png) width="280" | ![LCMV](/pictures/KemarVR_lcmv_orth_4000Hz_3D_mics1234.png)  width="280"|
| 4000 Hz | 4000 Hz | 
| MVDR beamformer steered toward the speech source at 1 m | LCMV beamformer with spatial null in the speech direction (Gram-Schmidt orthogonalized) |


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

<table>
  <tr>
    <td align="center"><img src="/pictures/mvdr_beampattern.png" width="280" /></td>
    <td align="center"><img src="/pictures/lcmv_beampattern.png" width="280" /></td>
    <td align="center"><img src="/pictures/polar_1kHz_4kHz.png" width="280" /></td>
  </tr>
  <tr>
    <td align="center"><small>MVDR beamformer steered toward the speech source at 1 m</small></td>
    <td align="center"><small>LCMV beamformer with spatial null in the speech direction<br>(Gram-Schmidt orthogonalized)</small></td>
    <td align="center"><small>Polar patterns at 1 kHz and 4 kHz<br>(MVDR in blue, LCMV in red)</small></td>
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










