# 3D Registration-Guided Deformable Residual Inpainting for ssEM Restoration (Accepted by Bioinformatics)

## Requirements
- Python 3.8
- PyTorch 1.9
- CUDA 11.0
- NumPy, SciPy, Matplotlib
- tqdm, h5py

You can install the required packages by running:

```bash
pip install -r requirements.txt
```

## Evaluation

```bash
python test.py --data_name test_data --base_input ./data --base_output ./results --base_unfold_model_path ./ckpt --base_inpainting_model_path ./ckpt --unfold_name LLR --inpainting_name MDRIN
```


## Training

```bash
python train_LLR.py --cfg ./configs/LLR.yaml
python train_MDRIN.py --cfg ./configs/MDRIN.yaml
```




## Data Preparation

We use three datasets: CREMI, AC34, and EFPL. Here we take the CREMI dataset as an example to demonstrate how to prepare training data.

1. **Download and Organize Data:**  
   Download the following files from the official CREMI website and place them into the `raw_data` folder:  
   - `sample_A_padded_20160501.hdf`  
   - `sample_B_padded_20160501.hdf`  
   - `sample_C_padded_20160501.hdf`  

2. **Data Augmentation:**  
   Navigate to the `utils` folder and run the following command:  
   ```bash
   cd utils
   python aug.py
   ```
   **Note:** Make sure to adjust the input and output folder paths in the script accordingly.

3. **Create Unfolded Data:**  
   Adjust the file paths as needed and run:  
   ```bash
   python make_unfold_data.py
   ```

4. **Create Inpainting Data:**  
   Adjust the file paths as needed and run:  
   ```bash
   python make_inpainting_data.py
   ```

The data preparation process for the AC34 and EFPL datasets is similar to that of CREMI. In the future, we plan to release the complete datasets for further research.




