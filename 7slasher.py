#!/usr/bin/env pythoin
# coding: utf-8

# In[1]:

import numpy as np
from tqdm import tqdm

def megaslasher(cube, m,s):
    # Get the dimensions of the input cube
    n = cube.shape[0]

    # Calculate the number of sub-cubes that can be created in each dimension
    num_sub_cubes = (n - m) // s + 1

    # Initialize an empty array to hold the sub-cubes
    sub_cubes=[]

    # Create the sub-cubes
    for i in range(num_sub_cubes):
        for j in range(num_sub_cubes):
            for k in range(num_sub_cubes):
                sub_cube = cube[i*s:i*s+m, j*s:j*s+m, k*s:k*s+m]
                sub_cubes.append(sub_cube)
    
    sub_cubes=np.array(sub_cubes)
    return sub_cubes

print("beginning 1st sim")

datapath="/vol/aibn1078/data1/talokda/y7channels_2new.npy"
ys=np.load(datapath,mmap_mode="r")
#xs=np.load("/vol/aibn1078/data1/talokda/x100_512_64_2new.npy",mmap_mode="r")

slys=megaslasher(ys,64,32)
#slxs=megaslasher(xs,64,32)
del ys
slys=slys.astype(np.float32)
np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_2new.npy",slys)
#np.save("/vol/aibn1078/data1/talokda/x7chan100_64_512_2new.npy",slxs)
del slys
print("done with ys")

print("beginning 2nd sim")

datapath="/vol/aibn1078/data1/talokda/y7channels_3new.npy"
ys=np.load(datapath,mmap_mode="r")
#xs=np.load("/vol/aibn1078/data1/talokda/x100_512_64_3new.npy",mmap_mode="r")

slys=megaslasher(ys,64,32)
#slxs=megaslasher(xs,64,32)
del ys
slys=slys.astype(np.float32)
np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_3new.npy",slys)
#np.save("/vol/aibn1078/data1/talokda/x7chan100_64_512_3new.npy",slxs)
del slys
print("done with ys")

print("beginning 3rd sim")

datapath="/vol/aibn1078/data1/talokda/y7channels_4new.npy"
ys=np.load(datapath,mmap_mode="r")
#xs=np.load("/vol/aibn1078/data1/talokda/x100_512_64_4new.npy",mmap_mode="r")

slys=megaslasher(ys,64,32)
#slxs=megaslasher(xs,64,32)
del ys
slys=slys.astype(np.float32)
np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_4new.npy",slys)
#np.save("/vol/aibn1078/data1/talokda/x7chan100_64_512_4new.npy",slxs)
del slys
print("done with ys")

#datapath="/vol/aibn1078/data1/talokda/y7channels_2_fixed.npy"
#ys=np.load(datapath,mmap_mode="r")

#slys=megaslasher(ys,64,32)
#del ys
#slys=slys.astype(np.float32)
#np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_2fixed.npy",slys)
#del slys
#print("done with ys")

#print("beginning 3rd sim")

#datapath="/vol/aibn1078/data1/talokda/y7channels_3_fixed.npy"
#ys=np.load(datapath,mmap_mode="r")

#slys=megaslasher(ys,64,32)
#del ys
#slys=slys.astype(np.float32)
#np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_3fixed.npy",slys)
#del slys
#print("done with ys")

#print("beginning 4th sim")

#datapath="/vol/aibn1078/data1/talokda/y7channels_4_fixed.npy"
#ys=np.load(datapath,mmap_mode="r")

#slys=megaslasher(ys,64,32)
#del ys
#slys=slys.astype(np.float32)
#np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_4fixed.npy",slys)
#del slys
#print("done with ys")
