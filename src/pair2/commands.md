# Running Pair 2

## Kaggle

Import RT_DETRv4_Kaggle.ipynb, enable Internet, and select T4 before starting. The notebook contains the scripts and pins the [upstream repository](https://github.com/RT-DETRs/RT-DETRv4) to 55fefaaed7efe2a5f72d0a18fd4e05965e35c292. The notebook creates a virtual environment that inherits Kaggle's CUDA-enabled PyTorch. It uses one GPU. Run through step 9 and download the ZIP immediately. If Google Drive throttles the download, copy the [official S file](https://drive.google.com/file/d/1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z/view) to /kaggle/working/pair2/small.pth and repeat step 4.

For Part B, attach [the team KITTI source](https://www.kaggle.com/datasets/klemenko/kitti-dataset) at /kaggle/input/datasets/klemenko/kitti-dataset. Set RUN_KITTI = True in the kernel before step 10. The original [conversion](https://www.kaggle.com/code/loainoureldeen/notebook10e5b78783) runs only if /kaggle/working/kitti-showdown/coco is absent. Keep the same session. Step 17 exports logs, environment, metrics, configs, image and plot. Download the ZIP before stopping the session. The trained student is separate at /kaggle/working/pair2/kitti-student.pth.

## Windows PowerShell

Run from the workspace containing work and outputs. The project uses Python 3.11.9 and Git 2.54.0.windows.1. The local GPU is an NVIDIA GeForce RTX 3050 Laptop GPU with 4 GB, driver 610.91. The driver reports CUDA 13.3 capability. The selected PyTorch build uses CUDA 11.8.

```powershell
$env:PAIR2_WORK = Join-Path $PWD 'work'
$env:PAIR2_BATCH = '2'
$src = Join-Path $PWD 'outputs/realtime-detection-showdown/src/pair2'
python -m venv work/env
$py = Join-Path $PWD 'work/env/Scripts/python.exe'
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
& $py -m pip install -r "$src/requirements.txt"
& $py "$src/setup_environment.py" clone checkpoint
& $py "$src/inference.py"
& $py "$src/evaluate_coco.py"
& $py "$src/report.py"
```

The local COCO download used the public Google Drive file and the S3 COCO archives, assembled as work/ann17.zip and work/val17.zip. The checkpoint SHA-256 is 238a3f6537bf3b75b55e73f91f9d4cec8d21259b4908b3f21896f3e038b5a3ee. This is a fingerprint of our download, not an author-signed checksum. The [bus image](https://github.com/ultralytics/yolov5/blob/master/data/images/bus.jpg) is a qualitative check at confidence 0.50. It is outside the AP calculation.

Part A uses the upstream small COCO config, removes the training-only teacher entry, disables backbone downloads and sets paths and batch size. The script calls the official solver's eval setup and engine.solver.det_engine.evaluate directly to retain unrounded statistics. This is the evaluation path used by train.py --test-only -r small.pth. It keeps the default COCO category mapping, 640 × 640 resize and 300 queries. No retraining or confidence filtering is applied. See results/environment.json and versions.txt under PAIR2_WORK for runtime details.

## Optional KITTI rerun on Kaggle

These commands use the notebook's environment variables and the scripts directory. This alternative uses batch 8 on T4. The recorded run below used batch 4 on Windows.

```bash
cd /kaggle/working/pair2/scripts
export PAIR2_WORK=/kaggle/working/pair2 PAIR2_BATCH=8 CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled
PY=/kaggle/working/pair2/venv/bin/python
$PY finetune_kitti.py --prepare
$PY finetune_kitti.py
$PY evaluate_kitti.py
$PY benchmark.py
$PY report.py
```

The wrapper calls the official detection solver's fit method with the generated train.yml, tuning=small.pth, seed 42, CUDA and AMP. Both wrappers register the upstream encoder's cached positional embeddings as nonpersistent buffers before moving the model to CUDA. This fixes the CPU/GPU mismatch encountered during the first local inference attempt and leaves the released state dictionary intact.

Five epochs, AdamW with base LR 0.0001 and backbone group LR 0.00001, betas 0.9/0.999, weight decay 0.0001 with the upstream normalization exemption, flat-cosine schedule with 100 warmup steps and two flat epochs. Fixed 640 × 640 inputs, mosaic and mixup disabled, no teacher or distillation. The validation-selected EMA checkpoint is training/best_stg1.pth. Separate annotation copies shift 1–8 to 0–7 to match the eight logits. Files in the shared split remain unchanged. Use a fresh training directory for a new run.

Only submit reviewed Pair 2 files. Keep data, weights, generated environments and private paths out of Git. Confirm the assigned upstream and pull with rebase before any future push.

## Local verification record

On 20 December 2026 we ran the Windows sequence with batch 2 and zero loader workers. The initial clone used git clone --depth 1 for the model. For the installation we used the upstream requirements plus transformers<5, gdown, matplotlib, pycocotools, timm, opencv-python-headless and nbformat. The complete environment is in ../../results/pair2/versions.txt. pip check passed. The full COCO run took 203 seconds in the official evaluation loop. The supplied coco.yml replaces the machine-specific work directory with $PAIR2_WORK for portability. The wrappers regenerate absolute paths at runtime.

Run the following to repeat the independent eight-class architecture measurement. This writes an untrained state dictionary outside the repository.

```powershell
& $py "$src/benchmark.py" --architecture
```

## Recorded KITTI run on 20 December 2026

Kaggle supplied CPU-only sessions for three T4 requests. We ran the original conversion cell in a private CPU kernel with klemenko/kitti-dataset, verified all counts and zipped the COCO directory. We downloaded and extracted it to work/kitti on the Windows machine. Each split contains its own images and _annotations.coco.json. The exact split is also checked by verify_kitti() before training and evaluation. The GPU run used the same local Python environment as Part A.

The following reproduces the subprocess calls after the Windows setup above. Use a fresh training output directory. The saved configs use $PAIR2_WORK as a portable path placeholder.

```powershell
$env:KITTI_ROOT = Join-Path $env:PAIR2_WORK 'kitti'
$env:PAIR2_BATCH = '4'
$env:OMP_NUM_THREADS = '3'
$env:WANDB_MODE = 'disabled'
Push-Location $env:PAIR2_WORK
& $py -u "$src/finetune_kitti.py"
& $py -u "$src/evaluate_kitti.py"
& $py "$src/benchmark.py" --local
& $py "$src/report.py"
Pop-Location
```

The solver uses 1,310 batches per epoch, 6,550 training steps in total. It replaces the incompatible COCO classification heads for eight classes. The upstream log uses zero-based epochs and calls its validation metrics test_coco_eval_bbox. The separate evaluate_kitti.py invocation is the only held-out test run. Validation.csv uses one-based epoch numbers.

To time the same trained model on a T4, place kitti-student.pth outside the team repository and run the following after setup and cloning. The default benchmark checks for T4 hardware. The --local flag records a separate diagnostic on the actual GPU.

```bash
$PY benchmark.py --student /path/to/kitti-student.pth
```

## Recorded T4 timing

Run T4_benchmark.ipynb with Internet and GPU T4 enabled and a private input containing only the trained kitti-student.pth. The notebook checks the hardware and file fingerprint, builds the eight-class model, loads the trained parameters strictly and invokes benchmark.py --student. It exports benchmark.json. The model weights remain outside Git.

We measured 52.15 FPS on one Tesla T4 with PyTorch 2.11.0+cu130 and CUDA 13.0. The original training and held-out evaluation ran on the RTX 3050. In results.csv the GPU column identifies the timing hardware for KITTI. No training was repeated on the T4.
