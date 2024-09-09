#!/usr/bin/env python
# coding: utf-8

import numpy as np
from tqdm import tqdm
#-----------------------------
#function that reconstructs the output into its original simulation box size

def reconstruct(prediction_path,ids_path,classes):
    lst=[] #Placeholder for list of output channels (one or many "big_cube"s)
    
    #loading ids and predictions
    ids=np.load(ids_path,mmap_mode="r")
    preds=np.load(prediction_path,mmap_mode="r")
    
    #Looping over the output classes, to re-construct a channel
    #of the big cube for each.
    for n in range(classes):
        big_cube=np.zeros(134217728)
        chan_preds=preds[:,n,:,:,:] #predictions in the nth channel
        
        for i in tqdm(range(len(ids))):
            k=ids[i].flatten() #Particle IDs per mini-cube
            p=chan_preds[i].flatten() #Prediction probabilities per mini-cube
        
            for j in range(len(p)):
                #keeping the maximum value of the particle's
                #classified instances in several overlapping mini-cubes.
                #The same can be done to obtain the mean value instead.
                big_cube[int(k[j])]=max([big[int(k[j])],p[j]])
                
        big_cube=big_cube.reshape(512,512,512)
        lst.append(big_cube) #in case the output is multi-channel
        print(len(lst)) #To check if the channels are being appended correctly.
        
    return np.array(lst)
#----------------------------------------------------------------------------
#Example run

#paths for NN prediction and list of particle ID cubes, also slashed into (64,64,64) with "slasher"
predpath="/vol/aibn1078/data1/talokda/nov2023mdls/predictions_UNETR7_other.npy"
idspath="/vol/calvin/data/talokda/new_simulations/id7100_64_512_4.npy"
clss=7 #number of output classes

#Reconstructing and saving
full_cube=reconstruct(predpath,idspath,clss)
np.save("/vol/aibn1078/data1/talokda/unetrreconstructed7_2.npy",full_cube)
