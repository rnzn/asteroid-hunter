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

# Run Aim 2 full 1,394-NEO mining scan (Balanced, Metals/PGM, or Water profile)
asteroid-hunter scan-mining --profile metals --output-html outputs/mining_report.html

# Launch local interactive FastAPI server (Aim 1 at /, Aim 2 mining dashboard at /mining)
asteroid-hunter serve --port 8080
```

## Aim 2: Multi-Commodity Asteroid Mining Prospecting

`asteroid-hunter scan-mining` screens **all ~1,394 physically/spectrally characterized SBDB NEOs** (via analytical Shoemaker–Helin $\Delta v$) alongside NASA JPL **NHATS** (`dv <= 10 km/s`), then deeply enriches 100% of all `X`/`M`/`E`/`P`-tagged NEOs plus top carbonaceous, silicate, and radar benchmarks via **IMCCE SsODNet Datacloud** (majority-vote taxonomy, albedo, bulk density, spin, and **Arecibo/Goldstone planetary radar `OC` cross-section $\rightarrow \hat{\sigma}_{OC}$ & circular polarization ratio $\mu_c$**) and **STScI MAST** public **JWST** spectra, computing 2027–2036 Lambert launch windows and 2D porkchop grids.

- **Planetary radar & optical disambiguation:** separates radar-confirmed metallic cores ($\hat{\sigma}_{OC} \ge 0.28, \mu_c \le 0.35$, e.g. `6178 1986 DA`) from coherent-backscatter E-type enstatites ($\mu_c \ge 0.55$, e.g. `3103 Eger`) and dark carbonaceous P-types ($p_V < 0.085$), while flagging uncharacterized low-$\Delta v$ targets honestly as `NEEDS_RECON`.
- **Dedicated commodity profiles:** switch instantly between **Balanced**, **Metals & PGM Ore** (meteorite-calibrated Pt/Pd/Ir/Rh ppm + Ni/Co assays), and **Water / Propellant Depot** rankings via `--profile` or the interactive dashboard toggle.

## Hardware Scaling

On high-RAM / multi-core / GPU workstations, Asteroid Hunter automatically scales:
- `ASTEROID_HUNTER_COMPUTE_BACKEND=auto` uses PyTorch CUDA/MPS when installed and available, falling back cleanly to vectorized NumPy on CPU.
- `ASTEROID_HUNTER_NUM_WORKERS` defaults to all logical CPU cores.
- `ASTEROID_HUNTER_CACHE_MAX_BYTES` defaults to 2 GB and can be raised (e.g., `50000000000` for 50 GB) for full multi-SCA Roman WFI and JWST campaigns.
