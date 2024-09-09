#!/usr/bin/env python
# coding: utf-8

import numpy as np
import pynbody
import math
from tqdm import tqdm
#-------------------------------------------------------------------
# dataprep is a function that reads the files and saves relevant data as arrays
def dataprep(halopath,particlepath,icpath):
    
    haloes=np.loadtxt(halopath,skiprows=1)
    particles=np.loadtxt(particlepath,skiprows=2)
    ic = pynbody.load(icpath)
    
    #list for halo masses and whether they are substructure
    masslist=haloes[:,3]
    subs=haloes[:,1]

    #Obtaining the density field and normalizing it into [0,1]
    rho=ic["rho"]
    x=(rho-max(rho))/(min(rho)-max(rho))

    #"y" will be a placeholder list for the log10(M_halo) of each particle
    y=0*rho
    
    # Loop to read the particle file, and only keep relevant particles.
    # This basically creates a list with the same length as "rho", with log10(M_halo)
    # for each particle in its respective cell. This works because in the initial conditions,
    # there is a one-to-one relationship between the particle IDs and the cell indices in the
    # simulation cube.
    
    l=0 #index for the halo mass/substructure status
    for i in tqdm(range(len(particles))):
        if particles[i,1]==1.0:
            if subs[l]==0.0: #Only keeping halos that are not a substructure of another
                y[int(particles[i,0])]=np.log10(masslist[l])
                #If the particle does not belong to a halo, y[id] stays 0.0. Otherwise it's log10(M_halo)
        else:
            l+=1
    k=(int(math.ceil(x.shape[0])**(1/3)))+1
    x=x.reshape(k,k,k)
    
    return x,y
#--------------------------------------------------------------------
# The "channels" function puts 1.0s in the cells of the particles
# that end up in a particular halo, and place the protohalo
# in a channel corresponding to its mass bin. Here, we have 7 channels,
# corresponding to 6 mass bins and an extra class for the particles that
# will remain uncollapsed.
# shape corresponds to the box side length L, y is the output of "dataprep",
# and channels is the number of channels (N+1) whereas N is number of mass bins.

def channels(y,shape,channels):
    
    array_shape = (int(shape**3), channels)
    array = np.zeros(array_shape)
    
    
    for i in tqdm(range(len(y))):
        
        k=y[i]
        
        if k<=11.0 and k!=0.0:
            array[i,0]=1.0
        if k>11.0 and k<=11.6 and k!=0.0:
            array[i,1]=1.0
        if k>11.6 and k<=12.2 and k!=0.0:
            array[i,2]=1.0
        if k>12.2 and k<=12.8 and k!=0.0:
            array[i,3]=1.0
        if k>12.8 and k<=13.4 and k!=0.0:
            array[i,4]=1.0
        if k>13.4 and k!=0.0:
            array[i,5]=1.0
        if k==0.0:
            array[i,6]=1.0
            
    array=array.reshape(shape,shape,shape,channels)
            
    return array #The output array has a shape of (L,L,L,channels)
#----------------------------------------------------------
# slasher is an additional function that slashes input/output cube into
# overlapping mini-cubes of a chosen size m, and a chosen overlap s

def slasher(cube, m,s):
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
#----------------------------------------------------------

#Example of a complete run on one simulation

# Paths for initial conditions, halo catalog, and particle file from
# the halo finder.
icpath="/vol/calvin/data/talokda/gdgtics/ics_gadget_2_new"
halopath="/vol/aibn1078/data1/talokda/512_100_2new_.0000.z0.000.AHF_halos"
particlepath="/vol/aibn1078/data1/talokda/512_100_2new_.0000.z0.000.AHF_particles"

print("applying dataprep to simulation")
x,y=dataprep(halopath,particlepath,icpath)

print("calculating mass bin channels for simulation")
ydat=channels(y,512,7)

print("slashing the inputs and outputs")
x_slashed=slasher(x,64,32)
y_slashed=slasher(ydat,64,32)

print("saving generated data")
np.save("/vol/aibn1078/data1/talokda/x_DS3_2new.npy",x)
np.save("/vol/aibn1078/data1/talokda/y_DS3_2new.npy",ydat)
np.save("/vol/aibn1078/data1/talokda/x_DS3_2new_64.npy",x_slashed)
np.save("/vol/aibn1078/data1/talokda/y_DS3_2new_64.npy",y_slashed)

print("done!")