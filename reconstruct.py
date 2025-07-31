#!/usr/bin/env python 
# coding: utf-8

import numpy as np
from tqdm import tqdm

def reconstruct(prediction_path, ids_path, classes):
    # Load data
    ids = np.load(ids_path, mmap_mode="r")                  # shape: (N_cubes, 64, 64, 64)
    preds = np.load(prediction_path, mmap_mode="r")         # shape: (N_cubes, C, 64, 64, 64)
    
    # Flatten cube dimensions
    n_voxels = 512 ** 3
    num_cubes = preds.shape[0]
    
    # Initialize arrays
    confidence = np.full(n_voxels, -np.inf, dtype=np.float32)
    softmax_output = np.zeros((classes, n_voxels), dtype=np.float32)

    # Iterate over mini-cubes
    for i in tqdm(range(num_cubes), desc="Aggregating mini-cube predictions"):
        k = ids[i].flatten()                                  # (64^3,)
        p = preds[i].reshape(classes, -1)                     # (C, 64^3)
        max_conf = p.max(axis=0)                              # (64^3,)

        for j in range(len(k)):
            idx = int(k[j])
            if max_conf[j] > confidence[idx]:
                confidence[idx] = max_conf[j]
                softmax_output[:, idx] = p[:, j]              # assign full vector

    # Reshape back to (C, 512, 512, 512)
    output = softmax_output.reshape(classes, 512, 512, 512)
    return output

# ---------------------------------------------------------------------
# Example usage

predpath = "/vol/aibn1078/data1/talokda/nov2023mdls/predictions_UNETR7_other.npy"
idspath = "/vol/calvin/data/talokda/new_simulations/id7100_64_512_4.npy"
clss = 7

# Reconstructing and saving
full_cube = reconstruct(predpath, idspath, clss)
np.save("/vol/aibn1078/data1/talokda/unetrreconstructed7_2.npy", full_cube)
