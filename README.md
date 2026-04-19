# MedTrace — Auditable AI Medical Image Reconstruction on Conflux

> Conflux Global Hackfest 2026 | Best AI + Conflux Project

MedTrace is an on-chain audit system for AI-powered medical image reconstruction. Built on FADFNet (Medical Image Analysis 2026), every step of the reconstruction pipeline is hashed and recorded on the Conflux blockchain — making AI decisions traceable, tamper-proof, and accountable.

---

## The Problem

AI-assisted medical image reconstruction is a black box. When a reconstructed CT or PET scan leads to misdiagnosis, there is no way to:

- Prove which model version was used
- Verify intermediate reconstruction results were not tampered with
- Locate which step in the pipeline caused the error

MedTrace solves this by creating an immutable audit trail for every inference.

---

## How It Works

```
Input Image (Low-dose CT/PET)
        ↓
Step 1: WTDM Decomposition (DTCWT)
        → Low-freq coeff hash  ──┐
        → High-freq coeff hash ──┤
Step 2: Dual-Branch Denoising    ├─→ All hashes + model weight hash
        → lf_out hash          ──┤    written to Conflux blockchain
        → hf_out hash          ──┤
Step 3: FD-FPFM Fusion           │
        → Final recon hash     ──┘
```

**What gets stored on-chain:**
- SHA-256 hash of each step's output
- Model weight hash (FADFNet checkpoint)
- Inference parameter hash (wave_level, dim, device, etc.)

**What stays off-chain:**
- Raw images (privacy)
- Model weights (size)
- Intermediate tensors (size)

This follows the same architecture used by Galeon + Samsung across 18 European hospitals.

---

## Features

- **Real AI inference** — FADFNet (DTCWT + Dual-Branch + CA-SCM + FD-FPFM)
- **6-step visualization** — View low/high frequency decomposition at each stage
- **Quality metrics** — PSNR, SSIM, RMSE displayed after each reconstruction
- **Anomaly detection** — Automatic flagging of abnormal step statistics
- **Inference parameter provenance** — Model weight hash + config hash on-chain
- **Step-level verification** — Download any intermediate result and verify against stored hash
- **MetaMask integration** — One-click submission to Conflux eSpace

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| AI Model | FADFNet (PyTorch 2.4.1, CUDA) |
| Blockchain | Conflux eSpace (EVM-compatible) |
| Smart Contract | Solidity 0.8.0 |
| Backend | Flask + Flask-CORS |
| Frontend | Vanilla HTML/JS + ethers.js 6.7 |
| Wallet | MetaMask |

---

## Deployed Contract

- **Network:** Conflux eSpace Testnet (Chain ID: 71)
- **Contract Address:** `0x33B863FCca0E2d4716Bf35CFC8A6badE8E5d0d80`
- **Explorer:** [View on ConfluxScan](https://evmtestnet.confluxscan.io/address/0x33B863FCca0E2d4716Bf35CFC8A6badE8E5d0d80)

---

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- Node.js 22+ (for contract deployment)
- MetaMask browser extension

### 1. Clone and setup

```bash
git clone https://github.com/Goldieluo1020/medtrace.git
cd medtrace
```

### 2. Install FADFNet

```bash
git clone https://github.com/MUMON-2002/FADFNet.git
cd FADFNet
conda env create -f environment.yml -p ~/.conda/envs/fadfnet
conda activate ~/.conda/envs/fadfnet
pip install flask flask-cors
```

### 3. Prepare a model checkpoint

Train FADFNet on your dataset or request pretrained weights from the authors:
`fuyu@lzu.edu.cn`

Place the checkpoint at:
```
FADFNet/checkpoints/demo/model_epoch_5.pkl
```

### 4. Start the backend

```bash
cd FADFNet
python app.py
# Backend running at http://127.0.0.1:5000
```

### 5. Start the frontend server

```bash
python3 -m http.server 8080
# Open http://localhost:8080/medtrace.html in Edge/Chrome with MetaMask
```

### 6. Connect MetaMask to Conflux eSpace Testnet

| Field | Value |
|-------|-------|
| Network Name | Conflux eSpace Testnet |
| RPC URL | https://evmtestnet.confluxrpc.com |
| Chain ID | 71 |
| Symbol | CFX |
| Explorer | https://evmtestnet.confluxscan.io |

Get testnet CFX: `https://efaucet.confluxnetwork.org`

---

## Project Structure

```
medtrace/
├── app.py              # Flask API — FADFNet inference + audit logic
├── medtrace.html       # Frontend — upload, reconstruct, verify, submit
├── requirements.txt    # Python dependencies
└── contracts/
    └── MedRecon.sol    # Solidity smart contract
```

---

## Smart Contract Interface

```solidity
// Store reconstruction audit record
function createRecord(
    bytes32 originalHash,
    bytes32 step1Hash,
    bytes32 step2Hash,
    bytes32 step3Hash,
    string memory modelVersion
) public returns (uint256 recordId)

// Retrieve stored record
function getRecord(uint256 recordId)
    public view returns (ReconRecord memory)

// Verify a specific step's hash
function verifyHash(uint256 recordId, uint8 step, bytes32 hashToVerify)
    public view returns (bool)
```

---

## Academic References

- **FADFNet:** Qian et al., *FADFNet: A Fine-tunable and Adaptive Decomposition-Fusion Network for Cross-dataset Low-dose CT and Low-dose PET Image Reconstruction*, Medical Image Analysis, 2026. [DOI](https://doi.org/10.1016/j.media.2026.104016)
- **Related work:** PROSIMA (arXiv:2512.00999) — Blockchain-based medical image reconstruction audit
- **Industry precedent:** Galeon + Samsung — 18 European hospitals, algorithm operations on-chain

---

## Why Conflux

Conflux's EVM-compatible eSpace allows seamless Solidity deployment while providing high throughput and low gas fees — critical for medical audit systems that may need to record thousands of inference events per day. The Tree-Graph consensus also provides stronger finality guarantees than traditional PoW chains.

---

## License

MIT
