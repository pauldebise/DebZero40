<h1 align="center">DebZero40</h1>

<p align="center">
  <strong>An open-source chess engine based on MCTS guided by a convolutional neural network.</strong><br>
  Inspired by AlphaZero and Leela Chess Zero.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python-blue" alt="Language">
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c" alt="Framework">
  <a href="https://github.com/pauldebise/DebZero40/actions/workflows/tests.yml"><img src="https://github.com/pauldebise/DebZero40/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/License-GPL%203.0-green" alt="License">
</p>

---

## About the project

**DebZero** is an experimental chess engine built to explore AlphaZero-style reinforcement learning.
It is live on [Lichess](https://lichess.org/@/debzero), where it has played more than **27,000 games** and currently holds around **2100 in bullet and rapid**. The engine runs on a Netcup VPS (2 vCPUs) at roughly **550 nodes per second**.

## Demo

<p align="center">
  <img src="docs/assets/debzero-demo.gif" alt="DebZero (Black) checkmates Z-O_AspenLabs in a 10+0 rapid game" width="420">
</p>

*DebZero (Black, 2082) vs Z-O_AspenLabs (2131), 10+0 rapid — final attack and mate on move 32. [View the game on Lichess](https://lichess.org/PIXbFsX0).*

## Key features

* **Monte Carlo Tree Search (MCTS):** the search is guided by the network's policy and value predictions.
* **Residual Convolutional Neural Network (ResNet):** a compact network with policy and WDL value heads.
* **PyTorch training, ONNX inference:** train on a GPU, play on a CPU.
* **UCI protocol support:** compatible with standard chess GUIs (Arena, Cute Chess, BanksiaGUI).
* **Measured strength:** changes are tested in paired games with confidence intervals; the reports are in [`docs/`](docs/).

## Architecture and How It Works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="DebZero40 architecture" width="850">
</p>

1. **Neural network:** the board is encoded as a tensor of 12 planes (legacy network) or 17 planes (v2/v3). The model outputs two values:
   - `Policy (p)`: a probability vector over 1,858 moves.
   - `Value (v)`: a WDL (Win/Draw/Loss) probability vector.
2. **MCTS:** the search uses both predictions to focus on promising branches and ignore bad ones early.

## Installation

### Prerequisites
* Python 3.11
* Optionally, a UCI-compatible GUI

### Steps
```bash
# Clone the repository
git clone https://github.com/pauldebise/DebZero40.git
cd DebZero40

# Create a virtual environment (with Python 3.11)
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the engine dependencies
pip install chess numpy onnxruntime
```

## Usage

```bash
python -m src.engine.uci
```

Or add the engine to a UCI GUI with the command `python -m src.engine.uci` (working directory: the repository root). The bot is also available on [Lichess](https://lichess.org/@/debzero).

## Training

The training code is in `src/train` (PyTorch). The data pipeline and training commands are described in [`docs/PIPELINE_V2.md`](docs/PIPELINE_V2.md).

## Documentation

The technical reports (in French) are in [`docs/`](docs/): engine audit, strength measurements, profiling, and the experiment log.

## License

GPL-3.0. See [LICENSE](LICENSE).
