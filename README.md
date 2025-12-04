# NeuroScience Lab POS Classification for MEG Data

## Table of Contents
1. [Create the Environment](#create-the-environment)
2. [Activate the Environment](#activate-the-environment)
3. [Train the Network](#train-the-network)
4. [Steps to Train the Network](#steps-to-train-the-network)
5. [Training Results](#training-results)
6. [Optional](#optional)

---

## Create the Environment
+ **Change Directory**
    ```bash
    cd neuroscience_lab_meg
    ```
+ **On Unix/Linux**
    ```bash
    conda env create -f environment_ubuntu.yml
    ```
+ **On Mac**
    ```bash
    conda env create -f environment_mac.yml
    ```

---

## Activate the Environment
Activate the environment using:
```bash
conda activate neuroscience_lab
```

---

## Train the Network
+ To train a **Fully Connected Network**, use the file:
    ```bash
    fully_connected_single_subject_classifier.py
    ```
+ To train a **1D Convolution Network**, use the file:
    ```bash
    conv1d_single_subject_classifier.py
    ```

---

## Steps to Train the Network
1. **Change to the `code` Directory**
    ```bash
    cd code
    ```

2. **Edit the Training File**
    Edit either `fully_connected_single_subject_classifier.py` or `conv1d_single_subject_classifier.py`, depending on the network choice.

3. **Specify the Location of `basedir`**
    - `basedir` is the directory where training statistics and results (e.g., TensorBoard logs, figures, and final results) will be saved.
    - **Important:** Ensure `basedir` is **empty** before starting the training process.

4. **Specify the Location of `data_directory`**
    - `data_directory` is the directory where MEG data (`*.fif` files) are stored.

5. **Run the Training Script**
    - Replace `your_network_filename.py` with the appropriate file name (e.g., `fully_connected_single_subject_classifier.py` or `conv1d_single_subject_classifier.py`):
      ```bash
      python your_network_filename.py
      ```
    - To store logs during the training process:
      ```bash
      python your_network_filename.py > training_stdout.txt
      ```

---

## Training Results
+ Subject-wise training statistics and results will be stored in the `basedir` location.

---

## Optional
To extract and save only the desired channels from MNE files (to save time during training):
```bash
python save_selected_channels.py --input_directory /path/to/input --output_directory /path/to/output --channels "A196,A197"
```
---


