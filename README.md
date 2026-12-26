# Asteroid Hunter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rnzn/asteroid-hunter/blob/main/notebooks/Asteroid_Hunter_Colab_GPU.ipynb)

Multi-telescope planetary defense (**Aim 1: city-killer NEOs, ~40–300 m**) and asteroid prospecting (**Aim 2: mining targets, composition & launch windows**) platform built across **Vera C. Rubin Observatory (LSST / Fink)**, **JWST (MIRI/NIRCam)**, **Nancy Grace Roman Space Telescope (WFI)**, **MPC**, and **NASA JPL** archives.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: enable GPU shift-and-stack acceleration on CUDA / Apple Silicon workstations
pip install -e ".[gpu]"

# Optional: install STScI's official Roman data models
pip install -e ".[roman]"

# Run offline synthetic injection-recovery + physics test suite
pytest -v

# Run Aim 1 end-to-end live demo (JPL Scout + MPC NEOCP + Fink LSST + MAST + synthetic JWST/Roman)
asteroid-hunter demo-live --output-html outputs/vetting_report.html

# Run Aim 2 live mining prospecting scan (NASA JPL NHATS + SBDB + IMCCE SsODNet + MAST JWST + 2027-2036 Lambert)
asteroid-hunter scan-mining --output-html outputs/mining_report.html

# Launch local interactive FastAPI server (Aim 1 at /, Aim 2 mining dashboard at /mining)
asteroid-hunter serve --port 8080
```

## Aim 2: Asteroid Mining Prospecting

`asteroid-hunter scan-mining` cross-matches NASA JPL **NHATS** accessible NEOs against **SBDB** physical/spectral parameters, **IMCCE SsODNet Datacloud** peer-reviewed literature (majority-vote taxonomy, albedo, bulk density, rotation period), and **STScI MAST** public **JWST** spectra, then computes 2027–2036 Earth-to-asteroid rendezvous launch windows and Δv porkchop grids using a universal-variable 2-body Lambert solver.

- **Explicit X-complex disambiguation:** separates dark carbonaceous P-types ($p_V < 0.085$), moderate-albedo M-metallic candidates ($0.085 \le p_V \le 0.30$), and bright E-enstatite bodies ($p_V > 0.30$), while flagging uncharacterized low-Δv targets honestly as `NEEDS_RECON`.
- **Transparent 0–100 score:** Accessibility / Δv (0–35) + Resource Value (0–30) + Composition Credibility (0–25) + Spin/Size/Orbit Feasibility (0–10).

## Hardware Scaling

On high-RAM / multi-core / GPU workstations, Asteroid Hunter automatically scales:
- `ASTEROID_HUNTER_COMPUTE_BACKEND=auto` uses PyTorch CUDA/MPS when installed and available, falling back cleanly to vectorized NumPy on CPU.
- `ASTEROID_HUNTER_NUM_WORKERS` defaults to all logical CPU cores.
- `ASTEROID_HUNTER_CACHE_MAX_BYTES` defaults to 2 GB and can be raised (e.g., `50000000000` for 50 GB) for full multi-SCA Roman WFI and JWST campaigns.
