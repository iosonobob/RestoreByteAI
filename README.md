# RestoreByteAI

Open-source software for advanced recovery and intelligent reconstruction of damaged, corrupted, or incomplete photographs.

It combines low-level JPEG/PNG binary structural analysis with deep learning models for global inpainting (**LaMa**) and selective face restoration (**GFPGAN**).

---

## Key Features

- 🛠️ **JPEG & PNG Binary Repair**: Fixes truncated, missing (SOI/EOI), or corrupted headers, aligns MCUs, resynchronizes restart intervals, and repairs Huffman scan entropy. Progressive JPEGs (WhatsApp, Facebook) are supported too.
- 🧠 **LaMa Inpainting**: Reconstruction of missing or corrupted regions from the context of the whole photo, with an edge-directed fill for thin strips.
- 👤 **Selective Face Restoration (GFPGAN)**: Restores facial details via affine warping and native landmarks, applied selectively only to faces intersecting damaged regions.
- 🔍 **Automatic Defect Detection**: The damage mask comes from the file itself (the MCUs the bitstream lost). Pixel-based detection is used only when the file gives no such evidence.
- 🎨 **Graphical User Interface (Tkinter GUI)**: Easy-to-use desktop interface to process individual photos or entire folders with progress tracking and status previews.
- ⚡ **GPU Acceleration (NVIDIA CUDA)**: Automatic detection and execution on compatible NVIDIA GPUs, with seamless fallback to CPU or OpenCV.
- 💻 **Command-Line Interface (CLI)**: Supports batch processing, recursive folder scanning, and automated workflows.

---

## Processing Pipeline

Each image goes through three sequential stages, from the lowest "physical" level (raw bytes) to the visual level (pixels).

```mermaid
graph TD
    A[Damaged File] --> B{1. Binary Repair}
    B -->|Structure OK| C[Structural Analysis]
    B -->|Repaired| C
    C --> D{2. Visual Analysis}
    D -->|No Damage| E[Save Intact Copy]
    D -->|Damage Detected| F[3. AI Reconstruction]
    F -->|Inpainting| G[LaMa / OpenCV]
    F -->|Faces| H[GFPGAN]
    G --> I[Final Output]
    H --> I
```

### 🔧 Stage 1: Binary Repair (File Structure)

Before analyzing pixels, the tool repairs the file at the byte-stream level:

- **Marker Analysis**: Detects and restores JPEG headers (SOI) and end-of-image markers (EOI).
- **Huffman Decoding & Resynchronization**: Scans MCU blocks across restart intervals. When a bitstream error occurs, it truncates or resynchronizes the stream to avoid decoder noise propagation and interpolates missing DC/AC blocks.
- **Progressive JPEG Repair**: Escapes false markers inside the scans, drops scans with an unreadable Huffman table, rebuilds a damaged color (DC) scan from both ends, and puts detail (AC) scans that slipped out of place back where they belong, which removes ghost edges.
- **Truncation Recovery**: Rebuilds closing markers on incomplete files to preserve all healthy image data.

### 🔍 Stage 2: Visual Analysis (Defect Detection)

Once the file is structurally valid, the pipeline inspects pixel-level anomalies:

- **Lost MCUs**: When the binary stage knows which MCUs are lost, only those (plus neighbors that do not match the rows around them) are rebuilt, even with `--force`.
- **Decoder Fills**: Otherwise, flat 128-gray areas are treated as damage, and flat black ones if decoding stopped early. `--force` also searches for neon spikes, blown-out white, and row bands, and can alter healthy saturated areas.
- **Mask Generation**: Builds a precise binary damage mask so AI models only reconstruct corrupted regions while leaving healthy pixels untouched.

### 🤖 Stage 3: AI Reconstruction (Inpainting & Faces)

The damage mask drives two deep learning models to restore missing regions:

- **LaMa**: Analyzes the whole photo (walls, sky, clothing, background), shrunk to a fixed long side, to synthesize coherent textures.
- **GFPGAN**: When the damage mask intersects a human face, restores eyes, nose, and mouth realistically while preserving undamaged facial areas.
- **Distance-Transform Blending**: Blends reconstructed regions smoothly back into the original image with inward feathering.

---

## System Requirements

- **Python**: 3.10 or higher
- **OS**: Windows, Linux, or macOS
- **Recommended GPU**: NVIDIA CUDA-compatible GPU (4–6 GB VRAM or more) for fast AI inference (also runs on CPU or OpenCV fallback).

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/iosonobob/RestoreByteAI.git
   cd RestoreByteAI
   ```

2. **Create a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux / macOS:
   source venv/bin/activate
   ```

3. **Install PyTorch with CUDA support** (if you have an NVIDIA GPU):
   Check [pytorch.org](https://pytorch.org/get-started/locally/) for the exact command. For example, for CUDA 12.4:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Graphical Mode (GUI)

Launch the interactive window:
```bash
python photorepair.py --gui
```
From the GUI you can add photos, select the output folder, and start the repair process.

### Command-Line Mode (CLI)

- **Repair a single photo**:
  ```bash
  python photorepair.py "path/to/damaged_photo.jpg" -o "repaired"
  ```

- **Repair an entire folder (including subfolders)**:
  ```bash
  python photorepair.py "C:\PhotosToRepair" -o "C:\RepairedPhotos" -r
  ```

- **Force deep visual scan on apparently intact images**:
  ```bash
  python photorepair.py "photo.jpg" --force
  ```

---

## License

This project is released under the [MIT](LICENSE) license.
