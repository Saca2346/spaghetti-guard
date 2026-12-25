# Spaghetti Guard

Cuts the bed and hotend heaters when a 3D print turns into spaghetti. A camera and a small neural network look at an Ender 3 Pro, and a separate relay board removes heater power.

![Exploded view of the enclosure](docs/enclosure.jpg)

> **Status: simulation and design.** The board has not been built and nothing here has been tested on a real printer. Do not rely on it as a safety device.

## How it works

![Block diagram: detection chain and trip chain](docs/system.png)

- **Detection.** A USB camera gives one frame per second. An INT8 MobileNetV2 (96×96 input) scores each frame, and the print is stopped after K frames in a row.
- **Trip.** An ESP32-S3 energizes two relays with normally open contacts. A power loss, a controller reset or an open E-stop loop de-energizes them, so the heaters switch off.

## What works and what does not

| Item | Result |
|---|---|
| Classification | 92.87 ± 1.73% accuracy over three training runs, on 2,000 synthetic images |
| False stops, K = 5 | 2.37 per hour in simulated video. The target is 0.01, so the stopping rule is not good enough yet |
| Board | 120 × 90 mm, KiCad DRC without electrical violations, 41 nets match the schematic. ERC not run |
| Enclosure | Six printed parts, all fit a 220 × 220 mm bed. The Orange Pi hole pattern still has to be measured |
| Isaac Sim scene | Written, not yet used for the results above. They come from the older 2D generator in `simulation/training` |

## Folders

| Folder | Content |
|---|---|
| `hardware/kicad` | Board `sgib.kicad_pro` (rev C) and system wiring, KiCad 7 or newer |
| `hardware/fabrication` | Gerbers, bill of materials, placement, STEP |
| `hardware/pdf` | Schematic, board and wiring to print |
| `enclosure` | STEP, STL, first-angle drawings (PDF, DXF) and the CadQuery scripts |
| `simulation/isaac` | Ender 3 Pro scene in USD and a dataset script for NVIDIA Isaac Sim (guide in Indonesian) |
| `simulation/training` | 2D image generator, training, INT8 quantization, evaluation and results |

![Ender 3 Pro scene: printer, normal prints and failures](docs/scene.jpg)

*Scene rendered with Blender Cycles from the USD file.*

## Before you build it

- The board is for the 24 V DC side only. Never connect it to 220 V AC mains.
- The bed draws about 9.2 A. It runs through relay K1 outside the board, with AWG 16 wire and a 15 A fuse.
- Turn on the ESP32-S3 task watchdog. If the firmware hangs with GPIO4 or GPIO5 high, the relays stay on until a reset.
- A welded relay contact is not covered. Keep Marlin thermal runaway protection on; this board is an extra layer.
- First power-up: 24 V supply limited to 0.5 A, no heaters connected.

## Run the training

```bash
cd simulation/training
mkdir out
pip install tensorflow-cpu scipy scikit-learn pillow matplotlib
python gen_dataset.py
python gen_eval.py                           # writes about 2.8 GB
python train_quant.py mobilenetv2_035 60 42
bash run.sh                                  # other seeds and the CNN baseline
python analyze2.py
```

By Saca Setya Wardana, Universitas Negeri Malang. [Portfolio](https://saca-portfolio.vercel.app)
