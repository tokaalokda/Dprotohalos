#!/usr/bin/env python
# coding: utf-8

# In[1]:

import numpy as np
import pynbody
import math
from tqdm import tqdm

print("defining paths")
#icpath1="/vol/calvin/data/talokda/gdgtics/ics_other_100"
#halopath1="/vol/calvin/data/talokda/newsim/ahf-v1.0-111_/ahf-v1.0-111/512_100_other_.0000.z0.000.AHF_halos"
#particlepath1="/vol/calvin/data/talokda/newsim/ahf-v1.0-111_/ahf-v1.0-111/512_100_other_.0000.z0.000.AHF_particles"

icpath2="/vol/calvin/data/talokda/gdgtics/ics_gadget_2_new"
halopath2="/vol/aibn1078/data1/talokda/512_100_2new_.0000.z0.000.AHF_halos"
particlepath2="/vol/aibn1078/data1/talokda/512_100_2new_.0000.z0.000.AHF_particles"

icpath3="/vol/calvin/data/talokda/gdgtics/ics_gadget_3_new"
halopath3="/vol/aibn1078/data1/talokda/512_100_3new_.0000.z0.000.AHF_halos"
particlepath3="/vol/aibn1078/data1/talokda/512_100_3new_.0000.z0.000.AHF_particles"

icpath4="/vol/calvin/data/talokda/gdgtics/ics_gadget_4_new"
halopath4="/vol/aibn1078/data1/talokda/512_100_4new_.0000.z0.000.AHF_halos"
particlepath4="/vol/aibn1078/data1/talokda/512_100_4new_.0000.z0.000.AHF_particles"

print("defining dataprep")

def dataprep(halopath,particlepath,icpath):
    
    haloes=np.loadtxt(halopath,skiprows=1)
    particles=np.loadtxt(particlepath,skiprows=2)
    ic = pynbody.load(icpath)
    
    masslist=haloes[:,3]
    subs=haloes[:,1]
    rho=ic["rho"]
    x=(rho-max(rho))/(min(rho)-max(rho))
    y=0*rho
    
    l=0

    for i in tqdm(range(len(particles))):
        if particles[i,1]==1.0:
            if subs[l]==0.0:
                y[int(particles[i,0])]=np.log10(masslist[l])
        else:
            l+=1
    k=(int(math.ceil(x.shape[0])**(1/3)))+1
    x=x.reshape(k,k,k)
    
    return x,y


print("defining channels function")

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
            
    return array
#######################################
#######################################
#FIRST SIMULATION

print("applying dataprep to first simulation")

x,y=dataprep(halopath2,particlepath2,icpath2)

print("calculating mass bin channels for first simulation")

ydat=channels(y,512,7)
ydat=ydat.astype(np.float32)
x=x.astype(np.float32)

#del x

print("saving x and y data for first simulation")

np.save("/vol/aibn1078/data1/talokda/x7chan_2new.npy",x)
np.save("/vol/aibn1078/data1/talokda/y7channels_2new.npy",ydat)

print("done!")

#######################################
del ydat
#######################################
#SECOND SIMULATION

print("applying dataprep to second simulation")

x,y=dataprep(halopath3,particlepath3,icpath3)

print("calculating mass bin channels for second simulation")

ydat=channels(y,512,7)
ydat=ydat.astype(np.float32)

#del x

print("saving y data for second simulation")
np.save("/vol/aibn1078/data1/talokda/x7chan_3new.npy",x)
np.save("/vol/aibn1078/data1/talokda/y7channels_3new.npy",ydat)

print("done!")

#######################################
del ydat
#######################################
#THIRD SIMULATION

print("applying dataprep to third simulation")

x,y=dataprep(halopath4,particlepath4,icpath4)

print("calculating mass bin channels for fourth simulation")

ydat=channels(y,512,7)
ydat=ydat.astype(np.float32)

#del x

print("saving y data for third simulation")
np.save("/vol/aibn1078/data1/talokda/x7chan_4new.npy",x)
np.save("/vol/aibn1078/data1/talokda/y7channels_4new.npy",ydat)

print("done!")

#######################################
#del ydat
#######################################
#FOURTH SIMULATION

#print("applying dataprep to fourth simulation")

#x,y=dataprep(halopath4,particlepath4,icpath4)

#print("calculating mass bin channels for fourth simulation")

#ydat=channels(y,512,7)
#ydat=ydat.astype(np.float32)

#del x

#print("saving y data for fourth simulation")

#np.save("/vol/aibn1078/data1/talokda/y7channels_4_fixed.npy",ydat)

#print("done!")

#######################################
#del ydat
#######################################
#print("finished all simulations!!")
