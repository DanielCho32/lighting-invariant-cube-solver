# Project Proposal: Lighting-Invariant Rubik’s Cube Scanner & Verified Solver

## 1. Executive Summary

Standard webcam-based Rubik’s cube solvers fail in real-world environments because naive color thresholds (HSV/RGB) break under warm lamps, dim lighting, webcam auto-white-balance drift, and specular glare. This project builds an end-to-end computer vision, calibrated ML, and exact constrained-inference pipeline that:

1. Scans all 6 faces of a standard Western $3 \times 3 \times 3$ stickered Rubik’s cube via webcam using a low-friction guided $3 \times 3$ overlay grid and multi-frame burst capture.
2. Uses **glare-aware interior patch extraction** (specular pixel rejection + spatial/temporal median) and treats **all 6 fixed center stickers** as a built-in color checker under the current lighting.
3. Estimates **calibrated color probabilities** per sticker via a compact **center-conditioned PyTorch MLP** trained with **linear-RGB physics-based lighting augmentations** and post-hoc temperature scaling.
4. Recovers the provably highest-likelihood **physically valid cube state** via **exact cubie-level K-best bipartite assignment** enforcing valid corner/edge identities and all three Rubik's cube parity laws, with **active single-face rescanning** when top-1 vs. top-2 uncertainty is too high.
5. Outputs a fast, near-optimal solution verified by an automated round-trip simulator.

## 2. Goals & Non-Goals

### Core Goals
* **Broad Lighting Robustness (Zero-Shot):** Generalize from neutral training scans + physics-based synthetic augmentations to unseen real-world lighting conditions—neutral daylight, warm indoor lamps ($\approx 2700\text{K}$), dim rooms, and direct specular glare—plus cross-cube shade variations across stickered cubes.
* **Exact Self-Healing State Recovery:** Recover the provably optimal physically valid cube state using cubie-level K-best assignment over all 8 corners and 12 edges with full parity enforcement.
* **Calibrated Uncertainty & Active Rescanning:** Quantify calibration with ECE/NLL and trigger targeted single-face rescans (capped at 2 retries) when the exact top-1 vs. top-2 valid-state margin falls below a validation-tuned threshold $\tau$.
* **Reproducible Offline Benchmarking:** Save raw burst captures labeled automatically via known scramble sequences so every ablation, calibration fit, and decoder experiment is 100% reproducible.

### Non-Goals (Scope Guardrails)
* **No automatic contour/pose detection in v1:** A low-friction guided $3 \times 3$ overlay grid ensures reliable localization even in dim/glare conditions where contour detectors fail.
* **No custom deep-learning solver from scratch:** A deterministic two-phase solver (`kociemba`) handles move generation so engineering focus stays on lighting-invariant perception and constrained decoding.
* **No non-standard color schemes or stickerless cubes in v1:** Scoped to standard Western color-scheme (`W/Y, R/O, B/G`) stickered cubes.
* **No heavy web dashboard:** Clean OpenCV window + CLI workflow.

## 3. System Architecture & Pipeline

1. **Low-Friction Guided Capture & Glare-Aware Patch Extraction**
   * Guided on-screen $3 \times 3$ overlay grid (`U → R → F → D → L → B` in Milestones 1–3; free-order scanning + 1,024-orientation inference in Milestone 4).
   * Attempts to lock webcam white balance and exposure on the first frame when supported by the camera/OS.
   * Captures a ~10-frame burst per face, samples the inner ~50% of each cell (avoiding black plastic borders), drops clipped specular highlight pixels when sufficient non-glare pixels remain, and computes spatial + temporal medians.
   * Lightweight quality check gently warns the user only if a center sticker is severely blown out or crushed dark, keeping scan friction minimal.

2. **All-6-Centers Color Conditioning & Physics-Based Augmentations**
   * All 6 fixed center stickers act as built-in color anchors for the cube under the current lighting and sticker shade profile.
   * Physics-based synthetic augmentations operate in **linear RGB** (undoing sRGB gamma before lighting transforms) to simulate Planckian color-temperature shifts ($\approx 2200\text{K}$–$9000\text{K}$), exposure/sensor noise, per-face webcam AWB/exposure drift, and partial-patch specular glare.

3. **Calibrated Center-Conditioned Classifier**
   * A compact PyTorch MLP classifies each sticker using its glare-filtered color features relative to all 6 center anchors, outputting calibrated probability distributions $P(c_i = k \mid x_i, \text{centers})$ over the 6 colors.
   * Temperature scaling is fitted on a held-out calibration split and verified via ECE and NLL.

4. **Exact Cubie-Level K-Best Constraint Decoder**
   * Formulates state recovery over the **8 corner cubies** (each with 3 orientations) and **12 edge cubies** (each with 2 orientations).
   * Solves exact $8 \times 8$ and $12 \times 12$ K-best bipartite assignment filtered by:
     * Valid distinct corner and edge identities (automatically guaranteeing 9 stickers of each color).
     * Corner orientation parity ($\sum \text{twists} \equiv 0 \pmod 3$).
     * Edge orientation parity ($\sum \text{flips} \equiv 0 \pmod 2$).
     * Matching corner and edge permutation parity.
   * Returns both the provably optimal valid state $S_1^*$ and the exact runner-up valid state $S_2^*$ in milliseconds.

5. **Active Rescanning Gate**
   * Computes the exact log-likelihood margin $\Delta = \log P(S_1^*) - \log P(S_2^*)$ (and checks for high-confidence sticker overrides or severe glare flags).
   * If $\Delta < \tau$ (tuned on a held-out calibration split to bound silent errors), prompts a targeted rescan of *only* the single most ambiguous face with a diagnostic hint, applies quality-aware replace/fusion, and caps retries at 2 per face before safely flagging unrecoverable lighting.

6. **Solver & Verification Gates**
   * Feeds the decoded state into `kociemba` wrapped behind two mandatory gates:
     * `verify_cube_laws(decoded_state) == True`
     * `apply_moves(decoded_state, solution) == SOLVED_STATE`

## 4. Evaluation & Benchmarking Plan

All scans are auto-labeled by applying generated random scrambles to a solved cube (zero manual labeling errors) and saved to an offline replay dataset:

* **Train + Calibration (Cube A, Neutral Lighting):** ~15–20 scrambles (810–1,080 stickers) + physics-based synthetic augmentations; held-out split for temperature scaling and $\tau$ tuning.
* **Zero-Shot Real Lighting Test (Cube A):** 10–15 scrambles per unseen real lighting slice:
  1. **Baseline Neutral:** Bright, neutral daylight / desk lamp.
  2. **Warm Indoor:** Heavy yellow/orange lamp tint ($\approx 2700\text{K}$).
  3. **Dim Room:** Low exposure, higher sensor noise.
  4. **Direct Glare:** Specular reflection on glossy stickers.
* **Cross-Cube Shade-Variation Slice (Cube B):** 5–10 scrambles on a second stickered cube with slightly different color shades.

### Ablation Ladder & Metrics
Compare: `Raw HSV` → `White-Balance Only + MLP` → `6-Center ΔE (Non-ML)` → `6-Center Conditioned MLP (Calibrated)` → `+ Exact Cubie K-Best Decoder` → `+ Active Rescanning Gate`.

Report: Per-Sticker Accuracy, Calibration (ECE & NLL before/after temperature scaling), Raw Valid-State Rate, Exact-State Recovery Rate, Silent-Error Rate & Rescan Rate, and Median Move Count.

## 5. Development Roadmap (4 Milestones)

* **Milestone 1: Deterministic Core, Guided Capture & Offline Dataset Tool**
  * Cube state representation, move simulator, scramble generator, full `verify_cube_laws`, `kociemba` wrapper with round-trip verification, `pytest` suite, glare-aware patch extractor, and OpenCV guided $3 \times 3$ burst capture CLI.
* **Milestone 2: Offline Dataset, Linear-RGB Augmentations & Calibrated Classifier**
  * Collect scramble-labeled dataset, implement linear-RGB physics augmentations, train center-conditioned PyTorch MLP + non-ML 6-center $\Delta E$ baseline, fit temperature scaling, and measure ECE/NLL.
* **Milestone 3: Exact Cubie K-Best Decoder, Active Rescanning & Full Ablation**
  * Implement exact $8 \times 8$ / $12 \times 12$ K-best parity-constrained decoder, tune active rescanning threshold $\tau$, and generate the reproducible ablation table across all lighting slices + Cube B.
* **Milestone 4: Free-Order Auto-Orientation, Polish & Resume Artifacts**
  * Add free-order face scanning with live remaining-face HUD and 1,024-orientation piece-consistency inference, finalize `README.md` with benchmark tables/failure notes, and record a 15–20s demo GIF.
