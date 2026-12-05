# Cell-sigmentater-flourecent-distrubution-plot-
The code was developed using Python 3.12.
<img width="1266" height="739" alt="image" src="https://github.com/user-attachments/assets/336079dd-a681-402f-97db-e1724be62beb" />

Workflow


What's in this repository
- SingleCellAnalysis.py	The app
- install_SingleCellAnalysis.bat	One-time installer. Sets up Python packages in a czi_env folder
- README.md	This guide

Requirements
- Windows 10 or 11
- Python 3.10, 3.11 or 3.12 from https://www.python.org/downloads/(opens in a new tab). Tick "Add python.exe to PATH" during setup.
- Optional but strongly recommended: an NVIDIA GPU with an up-to-date driver. Segmentation is much faster on the GPU.
- About 5 GB of free disk space (PyTorch with CUDA is large)

1) Download the app
Option A: 
On the repository page, click Code → Download ZIP.
Unzip it to a normal folder, for example C:\Tools\SingleCellAnalysis. 

Option B: with Git
git clone https://github.com/<your-username>/SingleCellAnalysis.git
cd SingleCellAnalysis

2) Install (once per computer)
option a) Double-click install_SingleCellAnalysis.bat.
    It will:
        find Python 3.10–3.12
        create a private environment in czi_env
        install PyTorch: the CUDA build if an NVIDIA GPU is found, otherwise the CPU build
        install Cellpose, PyQt6, aicspylibczi, numpy, pandas, matplotlib, scipy, openpyxl, tifffile and Pillow
        check that everything loads and print whether the GPU is used
        create run_SingleCellAnalysis.bat
        The packages live only inside czi_env, so they don't touch any other Python projects on the PC.
    Run the installer again if you:
-     move or rename the app folder
-     uninstall or upgrade your Python version
-     want fresh package versions (delete czi_env first)

option b) Manual install (alternative)
- Open CMD in the app folder and paste the following:
py -3.12 -m venv czi_env
czi_env\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
czi_env\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
czi_env\Scripts\python.exe -m pip install cellpose PyQt6 aicspylibczi numpy pandas matplotlib scipy openpyxl tifffile pillow
czi_env\Scripts\python.exe -c "import torch; print('GPU:', torch.cuda.is_available())"
Install PyTorch before Cellpose, otherwise Cellpose pulls in the CPU-only build. No NVIDIA GPU? Leave out --index-url ... on the PyTorch line.

3) run the script in a CUDA envirev=ment with pytorch
   
4) Prepare your images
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

5) Run an analysis
Double-click run_SingleCellAnalysis.bat.
Click Choose parent folder… and select your experiment folder.
Check the condition list. Reorder with ↑ / ↓, set colours with Colour…, and keep Pool replicates (#1, #2, …) ticked to merge replicates.
Pick the negative control. The Low / High population gates are set from its distribution (default +2.0 SD and +3.75 SD).
Check the settings: Use GPU, Skip cells touching the edge, Subtract background, Reuse saved masks, Save overlay PNGs. Optional: click Test calibration to let the app estimate cell diameter and thresholds from sample images.
Click ▶ Segment + measure. Progress and messages show in the log. Stop cancels the run.
Look at the results in the tabs:
Table: a summary and per-cell measurements
Histogram: the IntDen distribution per condition with the gate lines (number of cells, or tick Show as % of cells)
Populations: the Low / Medium / High share per condition
Significance and Per folder: statistical tests and per-replicate values
Bar comparison: a chosen value per condition with significance brackets
Click Export Excel to save all tables and figures. Every chart also has Copy and Save… buttons.
To make figure panels for a single image, use Overlay from one CZI….

Where results are saved
Everything goes into _analysis_output\ inside your experiment folder:

<experiment>_analysis.xlsx: the Excel export
saved cell masks, reused on the next run when Reuse saved masks is on
auto_calibration.json: calibration results
overlay_images\: overlay panels

