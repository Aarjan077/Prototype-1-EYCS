# EYCS – Prototype 1 (Windows)

Open the **EYCS_prototype1** folder in Visual Studio Code, then open **Terminal → New Terminal** (PowerShell).

### Step 1 – Create a virtual environment

*"py -3.11 -m venv .venv"*

### Step 2 – Upgrade pip

*".\\.venv\\Scripts\\python.exe -m pip install --upgrade pip"*

### Step 3 – Install the required libraries

*".\\.venv\\Scripts\\python.exe -m pip install numpy==1.26.4 mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 pygame==2.6.1"*

### Step 4 – Check the libraries

*".\.venv\Scripts\python.exe -m pip show opencv-contrib-python mediapipe numpy pygame"*

### Step 5 – Run EYCS

*".\\.venv\\Scripts\\python.exe eycs.py"*

**Important:** Keep `eycs.py` and the `sounds` folder inside `EYCS_prototype1`. The audio recordings in `sounds` should be `.wav` files. This version requires Python **3.11** to be installed alongside any newer Python version you may have. For later runs, repeat **Step 5** only.
