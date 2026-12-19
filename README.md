# Evaluation of REF_CRN_UNet on couples {clean, mvdr_out}

Reference evaluation suite for `REF_CRN_UNet` operating on aligned `{clean, mvdr_out}` pairs (post-MVDR speech enhancement, 16 kHz, 150 Hz high-pass pre-conditioned).

This evaluation is the continuation of the project [KEMAR-VR_Headset_Acoustic_Beamforming_with_Mesh2HRTF](https://github.com/DrStef/KEMAR-VR_Headset_Acoustic_Beamforming_with_Mesh2HRTF/blob/main/README.md), where we develop a BEM model of the KEMAR + VR Headset equipped with a linear endfire microphone array. From that model, we extract both **MVDR** and **LCMV** (source-nulling) filters, which drive the second part of the project: [3DAuralization_Kemar_VRHeadset_mics1234_v001](https://github.com/DrStef/3DAuralization_Kemar_VRHeadset_mics1234_v001), a speech + restaurant ambiance demo evaluating MVDR and a pseudo-GSC Wiener post-filter, complete with a demo video and **PESQ**, **STOI**, and **WER** results.

This repository is the logical next step: we generate a dataset of 1-second `{clean, mvdr_out}` segments and replace the pseudo-GSC post-filter with a `REF_CRN_UNet` denoiser operating on `{clean, mvdr_out}` pairs. An extension to `{clean, mvdr_out, lcmv_out}` triplets, introducing a noise reference directly into the network, is planned.


## Scope
- Inputs: spatially filtered `mvdr_out` paired with time-aligned `clean` reference (`lag` verified per array; `NoiseChannel` locked to `SpeechChannel` when GSC post-filters are compared).
- Baselines: `mic1`, `MVDR`, pseudo-GSC (`Wiener`, `Ephraim-Malah`), `TSNR-HRNR`, and `REF_CRN_UNet`.
- Metrics: PESQ / STOI (when reference alignment holds), WER via `jiwer` with text normalization and fixed ASR model.

## Reference Setup Example: KEMAR + VR Headset (`array 1234`)
- **Array:** 4-channel microphone array `1234` mounted on KEMAR + VR Headset.
- **Signal chain:** `array 1234` mixtures → `MVDR` (`mvdr_out`) → optional pseudo-GSC post-filters (`Wiener`, `Ephraim-Malah`) → `REF_CRN_UNet` evaluated on aligned `{clean, mvdr_out}` pairs.
- **Pre-conditioning:** 150 Hz high-pass filter, verified sample-rate/length alignment, and fixed ASR/normalization protocol (`jiwer`).
