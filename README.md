# Evaluation of REF_CRN_UNet on couples {clean, mvdr_out}

Reference evaluation suite for `REF_CRN_UNet` operating on aligned `{clean, mvdr_out}` pairs (post-MVDR speech enhancement, 16 kHz, 150 Hz high-pass pre-conditioned).

## Scope
- Inputs: spatially filtered `mvdr_out` paired with time-aligned `clean` reference (`lag` verified per array; `NoiseChannel` locked to `SpeechChannel` when GSC post-filters are compared).
- Baselines: `mic1`, `MVDR`, pseudo-GSC (`Wiener`, `Ephraim-Malah`), `TSNR-HRNR`, and `REF_CRN_UNet`.
- Metrics: PESQ / STOI (when reference alignment holds), WER via `jiwer` with text normalization and fixed ASR model.

## Reference Setup Example: KEMAR + VR Headset (`array 1234`)
- **Array:** 4-channel microphone array `1234` mounted on KEMAR + VR Headset.
- **Signal chain:** `array 1234` mixtures → `MVDR` (`mvdr_out`) → optional pseudo-GSC post-filters (`Wiener`, `Ephraim-Malah`) → `REF_CRN_UNet` evaluated on aligned `{clean, mvdr_out}` pairs.
- **Pre-conditioning:** 150 Hz high-pass filter, verified sample-rate/length alignment, and fixed ASR/normalization protocol (`jiwer`).
