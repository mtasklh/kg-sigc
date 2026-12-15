# KG-SIGC 


## 1　Installation
Python 3.11 or 3.12 is recommended. Select the appropriate Python interpreter in PyCharm, extract the project files, and open a terminal in the directory containing start.py.

Existing compatible installations of PyTorch and torchvision can be retained. If you are using an NVIDIA GPU, install a CUDA-enabled version of PyTorch for your current environment by following the instructions on the PyTorch installation page. Install the remaining dependencies as follows:

```powershell
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

If the last output is True, the GPU will be used by default. If it is False, the project can still run on the CPU. The project depends only on PyTorch, torchvision, NumPy, Pillow, and openpyxl.

## 2　Quick Reproduction

```powershell
python verify.py
python run.py --dataset UCM --features example/UCM_vgg16.npz --split 1 --preset standard --seeds 42 123 3407 --device cpu --threads 3 --out results/replay
```

## 3　Training


Open start.py and modify the configuration at the beginning of the file. Each dataset path must point to the directory directly containing the class-specific subdirectories. For example, the UCM directory should contain subdirectories such as agricultural and airplane, the AID directory should contain Airport and BareLand, and the NWPU directory should contain airplane and airport.

```python
IMAGES = {
    "UCM":  r"D:\Datasets\UCMerced_LandUse\Images",
    "AID":  r"D:\Datasets\AID",
    "NWPU": r"D:\Datasets\NWPU-RESISC45",
}
DATASETS = ["UCM"]
SPLIT = "1"
PRESET = "standard"
SEEDS = [42, 123, 3407]
VGG_BATCH = 16
WEIGHTS = ""
FLIP = False
MODE = "train"
```




## 4　Further Hyperparameter Tuning


The base configuration in grid.json serves as the starting point, while each configuration in candidates overrides the corresponding parameters. Adjustable hyperparameters include global_weight, power, tf, idf, tau, residual, uucc, temperature, visual_lr, graph_lr, vae_lr, and kl.

New images do not require labels. Predictions can be generated using your trained model weights while preserving the original directory structure. The outputs are calibrated classification scores rather than probabilities.


## 5

 `--features features/UCM.npz`。

```powershell
python prepare.py --zips "D:\Datasets\triples" --dataset all --split-seed 42
python semantic.py --dataset all --epochs 500 --seed 42
python index_splits.py
python export_features.py --dataset UCM --images "D:\Datasets\UCMerced_LandUse\Images" --out features/UCM.npz
```

To perform automated unit tests, run: `python -m unittest -v`。