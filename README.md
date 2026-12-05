# Cell-sigmentater-flourecent-distrubution-plot-
The code was developed using Python 3.12.
<img width="1279" height="764" alt="image" src="https://github.com/user-attachments/assets/1c0f0c54-71eb-468c-ac28-3288ea67a08a" />


# **Requirements**
- Windows 10 or 11
- (installer): Python 3.10, 3.11 or 3.12 from https://www.python.org/downloads/(opens in a new tab). Tick "Add python.exe to PATH" during setup.
- (conda): Miniconda(opens in a new tab) or Anaconda
- Optional but strongly recommended: an NVIDIA GPU with an up-to-date driver. Segmentation is much faster on the GPU.
- About 5 GB of free disk space (PyTorch with CUDA is large)

# **1) Download the app**
- Option A: ZIP
  * On the repository page, click Code → Download ZIP.
  * Unzip it to a normal folder, for example C:\Tools\SingleCellAnalysis.

- Option B: with Git
  * git clone https://github.com/alexanderlauna119-ai/Cell-sigmentater-flourecent-distrubution-plot-.git
  *  cd Cell-sigmentater-flourecent-distrubution-plot-
  
# **2) Install (once per computer)**
- Option A: installer
  * Double-click install_SingleCellAnalysis.bat. It will:
  * find Python 3.10–3.12
  * create a private environment in czi_env
  * install PyTorch: the CUDA build if an NVIDIA GPU is found, otherwise the CPU build
  * install Cellpose, PyQt6, aicspylibczi, numpy, pandas, matplotlib, scipy, openpyxl, tifffile and Pillow
  * check that everything loads and print whether the GPU is used
  * create run_SingleCellAnalysis.bat

The packages live only inside czi_env, so they don't touch any other Python projects on the PC.
Run the installer again if you: move or rename the app folder, uninstall or upgrade your Python version, want fresh package versions
  
- Option B: conda environment with PyTorch
  * Open Anaconda Prompt (not normal CMD) and run:
conda create -n singlecell python=3.12 -y
conda activate singlecell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install cellpose PyQt6 aicspylibczi numpy pandas matplotlib scipy openpyxl tifffile pillow
python -c "import torch; print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
The last line should print GPU: True and the name of your graphics card.
Install PyTorch before Cellpose, otherwise Cellpose installs the CPU-only version.
No NVIDIA GPU? Leave out --index-url ... on the PyTorch line.

# **3) Start the app**
- Option A: double-click run_SingleCellAnalysis.bat.
- Option B: open Anaconda Prompt and run:
conda activate singlecell
cd /d C:\Tools\SingleCellAnalysis(Replace the path with the folder where you put the app.)
python SingleCellAnalysis.py


**4) Prepare your images**

Make one parent folder per experiment. Each subfolder is one condition. Folders ending in (#1), (#2), (#3) are biological replicates, and the app pools them into one condition.

Experiment_2026-12-05\
├── AS+ (#1)\        image1.czi, image2.czi, ...
├── AS+ (#2)\
├── AS+ (#3)\
├── Caffeine (#1)\
├── Caffeine (#2)\
├── Caffeine (#3)\
├── CPA (#1)\
├── CPA (#2)\
└── CPA (#3)\
Only folders that contain .czi files count as conditions. Folders starting with _ or . are ignored.
Keep image folders separate from the app folder.
You can rename .czi files freely. A renamed image just gets segmented again.
Folder names matter: keep the replicate format consistent (Name (#1)).

# **5) Run an analysis**
Click Choose parent folder… and select your experiment folder.
Check the condition list. Reorder with ↑ / ↓, set colours with Colour…, and keep Pool replicates (#1, #2, …) ticked to merge replicates.
Pick the negative control. The Low / High population gates are set from its distribution (default +2.0 SD and +3.75 SD).
Check the settings: Use GPU, Skip cells touching the edge, Subtract background, Reuse saved masks, Save overlay PNGs. Optional: click Test calibration to let the app estimate cell diameter and thresholds from sample images.
Click ▶ Segment + measure. Progress and messages show in the log. Stop cancels the run.
Look at the results in the tabs:
- Table: a summary and per-cell measurements
  * <img width="727" height="216" alt="image" src="https://github.com/user-attachments/assets/4d229670-6cc9-43b0-b6f0-367217683c06" />

- Histogram: the IntDen distribution per condition with the gate lines (number of cells, or tick Show as % of cells)
  * <img width="725" height="660" alt="image" src="https://github.com/user-attachments/assets/65e02117-d8f8-40ab-849d-3a460d15682a" />

- Populations: the Low / Medium / High share per condition
  * <img width="721" height="658" alt="image" src="https://github.com/user-attachments/assets/a66f25ad-7771-4ea5-a903-0c51b9736ac9" />

- Significance and Per folder: statistical tests and per-replicate values
- Bar comparison: a chosen value per condition with significance brackets
  * <img width="725" height="451" alt="image" src="https://github.com/user-attachments/assets/67e41ffa-7558-432b-bcf4-e56c5d011c46" />


Click Export Excel to save all tables and figures. Every chart also has Copy and Save… buttons.
To make figure panels for a single image, use Overlay from one CZI….

Where results are saved
Everything goes into _analysis_output\ inside your experiment folder:

<experiment>_analysis.xlsx: the Excel export
saved cell masks, reused on the next run when Reuse saved masks is on
auto_calibration.json: calibration results
overlay_images\: overlay panels
