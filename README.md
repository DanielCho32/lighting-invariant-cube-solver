# Lighting-Invariant Rubik's Cube Scanner & Verified Solver

An end-to-end computer vision, calibrated ML, and exact constrained-inference pipeline that scans a $3 \times 3 \times 3$ Rubik's cube via webcam under challenging lighting (warm lamps, dim rooms, glare) and outputs a verified near-optimal solution.

See [PROPOSAL.md](./PROPOSAL.md) for the full technical design, ablation plan, and milestones.

## Key Technical Highlights
- **Glare-Aware Multi-Frame Patch Extraction:** Inner-cell sampling with specular pixel rejection and spatial/temporal median aggregation across a ~10-frame burst.
- **All-6-Centers Color Conditioning:** Uses all 6 fixed center stickers as a built-in color checker so a compact calibrated PyTorch MLP adapts zero-shot to unseen ambient lighting and cross-cube sticker shade variations.
- **Exact Cubie-Level K-Best Decoder:** Solves parity-constrained $8 \times 8$ corner and $12 \times 12$ edge K-best bipartite assignment in milliseconds to recover the provably optimal valid state and exact top-1 vs. top-2 confidence margin.
- **Active Rescanning & Round-Trip Verification:** Prompts targeted single-face rescans when uncertainty exceeds a validation-tuned threshold $\tau$, and verifies every solution with `apply_moves(state, solution) == SOLVED_STATE`.

## Project Structure
```text
src/cube_solver/
├── cube/       # CubeState, move simulator, scramble generator, cube-law & round-trip verifiers
├── vision/     # Glare-aware patch extraction & multi-frame aggregation
├── capture/    # Guided 3x3 OpenCV webcam capture & scramble auto-labeling CLI
├── model/      # (M2) Linear-RGB augmentations, 6-center MLP, ΔE baseline, temperature scaling
├── decoder/    # (M3) Exact cubie-level K-best parity-constrained decoder & rescan gate
├── solver/     # Two-phase Kociemba wrapper with mandatory verification gates
└── eval/       # (M2/M3) Offline replay benchmark & ablation runner
tests/          # pytest verification suite
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

### Interactive 3D Web App (Hands-Free Auto-Scan + Animated 3D Guide)
```bash
cube-app
```
Opens a local web app (`http://127.0.0.1:8765`) with **hands-free auto-capture** (hold each face steady—no spacebar needed!), active single-face rescanning, twisted-corner detection, and an **interactive Three.js 3D Rubik's cube** with plain-English step-by-step instructions.

### Live CLI Scanner & Verified Solver (Free-Order or Guided)
```bash
# Scan all 6 faces in ANY order & rotation, with active single-face rescanning:
cube-solve --mode free

# Or use fixed guided turn prompts:
cube-solve --mode guided
```

### Offline Dataset Capture, Training & Full Ablation Benchmark
```bash
# 1. Capture scramble auto-labeled scans:
cube-capture --mode dataset --lighting neutral --cube cube_a

# 2. Train & calibrate MLPs (6-center MLP + white-balance baseline):
python -m cube_solver.model.train --data-dir data --lighting neutral --cube cube_a

# 3. Run full 6-stage ablation benchmark:
python -m cube_solver.eval.benchmark --data-dir data --retrain --include-synthetic
```

## Benchmark Results (Zero-Shot Lighting Robustness)

All models are trained **strictly on neutral-lighting scans** (`cube_a`, 15 scramble-labeled scans) with linear-RGB physics augmentations, then evaluated zero-shot on unseen real dim-room scans (10 scans) and synthetic warm/glare stress slices (25 scans each).

| Pipeline Stage | Real Neutral (15 scans) | Real Dim (10 scans, Zero-Shot) | Synth Warm 2500K | Synth Glare |
| :--- | :---: | :---: | :---: | :---: |
| **Raw HSV** | 26.7% *(92.1% stk)* | 0.0% *(74.6% stk)* | 0.0% *(54.1% stk)* | 0.0% *(81.8% stk)* |
| **White-Balance-Only MLP** | 93.3% *(99.9% stk)* | 0.0% *(86.2% stk)* | 8.0% *(91.6% stk)* | 0.0% *(82.7% stk)* |
| **6-Center $\Delta E$ (Non-ML)** | 93.3% *(99.6% stk)* | 0.0% *(90.8% stk)* | 4.0% *(86.5% stk)* | 0.0% *(69.2% stk)* |
| **6-Center MLP (Calibrated)** | 86.7% *(99.6% stk)* | 40.0% *(97.9% stk)* | 4.0% *(92.3% stk)* | 0.0% *(89.8% stk)* |
| **+ Exact Cubie K-Best Decoder** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **+ Active Rescanning Gate** | **0.0% err** *(0% rescan)* | **0.0% err** *(0% rescan)* | **0.0% err** *(36% rescan)* | **0.0% err** *(80% rescan)* |

*Percentages report exact 54-sticker full-cube state recovery (and per-sticker non-center accuracy in parentheses). Real `warm`, `glare`, and cross-cube `cube_b` slices can be evaluated anytime with `python -m cube_solver.eval.benchmark --data-dir data --retrain`.*
