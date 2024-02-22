#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pynbody
from tqdm import tqdm
import matplotlib.pyplot as plt


# In[2]:


y=np.load("/vol/aibn1078/data1/talokda/cnnreconstructed7_4mean.npy",mmap_mode="r")
org=np.load("/vol/aibn1078/data1/talokda/y7channels_4_fixed.npy",mmap_mode="r")
icpath="/vol/calvin/data/talokda/gdgtics/ics_gadget_4_100"
halopath="/vol/aibn1078/data1/talokda/sims/512_100_4_.0000.z0.000.AHF_halos"
particlepath="/vol/aibn1078/data1/talokda/sims/512_100_4_.0000.z0.000.AHF_particles"


# In[3]:


ic=pynbody.load(icpath)
haloes= np.loadtxt(halopath,skiprows=1)
particles=np.loadtxt(particlepath,skiprows=1)
ids=haloes[:,0]
masses=np.log10(haloes[:,3])
nums=haloes[:,4]

# In[71]:

halos=np.where(masses==masses[10000])
len(halos[0])


# In[72]:


int(haloes[:,0][10000])


# In[73]:


np.log10(haloes[:,3][10000])


# In[74]:


haloes[:,4][10000]


# In[75]:


haloids=ids[halos]
len(haloids)


# In[ ]:


prtcls=[]

for i in tqdm(range(len(particles))):
    for j in range(len(haloids)):
        if particles[i,1]==haloids[j]:
            listofprts=[]
            print("found!")
            k=i+1
            while particles[k,1]==1.0:
                listofprts.append(particles[k,0])
                k=k+1
                
            prtcls.append(listofprts)


# In[ ]:


pos=ic["pos"]


# In[ ]:


def distance_with_PBC(pos1, pos2, box_length):
    dr = np.abs(pos1 - pos2)
    dr = np.where(dr > 0.5 * box_length, box_length - dr, dr)
    return np.sqrt(np.sum(dr**2))


# In[ ]:


posslist=[]
for i in tqdm(range(len(prtcls))):
    prtclspos=[]
    ours=prtcls[i]
    for j in range(len(ours)):
        prtclspos.append(pos[int(ours[j])])
        
    posslist.append(prtclspos)


# In[ ]:


cents=[]
posslist=np.array(posslist)

for i in tqdm(range(len(posslist))):
    ours=posslist[i]
    ours.shape
    xc=np.mean(ours[:,0])
    yc=np.mean(ours[:,1])
    zc=np.mean(ours[:,2])
    cents.append([xc,yc,zc])


# In[ ]:


distancelist=[]


for i in tqdm(range(len(posslist))):
    ours=posslist[i]
    distances=[]
    
    for j in range(len(ours)):
        distances.append(distance_with_PBC(ours[j], cents[i], 100))
    
    distancelist.append(distances)


# In[ ]:


distlist=[]
centlist=[]
halolist=[]

for i in range(len(distancelist)):
    ours=distancelist[i]
    if max(ours)<=5.0:
        distlist.append(ours)
        centlist.append(cents[i])
        halolist.append(halos[0][i])


# In[15]:


cents = centlist
distancelist = distlist


# In[16]:


halos=halolist


# In[19]:


allids=[]
rads=[]
alldists=[]

for i in tqdm(range(len(distancelist))):
    ours=distancelist[i]
    n=max(ours)
    radius = n #or might be a float if you already know your units
    centre = cents[i]
    sphere = ic[pynbody.filt.Sphere(radius, centre)]
    print("done with sphere")
    rads.append((3*(haloes[:,3][halos[i]]/np.mean(((sphere["rho"])*10**10)))/(4*np.pi))**(1/3))
    print("ids")
    allids.append(sphere["iord"])
    print("dists")
    distsphere = [distance_with_PBC(pos,centre,100) for pos in sphere["pos"]]
    alldists.append(distsphere)


# In[20]:


mask=y[2]
mask=mask.flatten()
truth=org[:,:,:,2]
truth=truth.flatten()


# In[21]:

distlist=[]
centlist=[]
idlist=[]
radslist=[]

#fixing

for i in tqdm(range(len(alldists))):
    ours=alldists[i]
    if max(ours)<=5.0:
        distlist.append(ours)
        centlist.append(cents[i])
        radslist.append(rads[i])
        idlist.append(allids[i])


# In[15]:


cents = centlist
alldists = distlist
allids=idlist
rads=radslist


for i in tqdm(range(len(alldists))):
    alldists[i]=alldists[i]/rads[i]

# In[22]:

idslisst=np.array([item for sublist in allids for item in sublist])
distslisst=np.array([item for sublist in alldists for item in sublist])

# In[24]:

reals=truth[idslisst]
fakes=mask[idslisst]

# In[41]:

k,dbins=np.histogram(distslisst,bins=18)

print(max(distslisst))

# In[42]:

inpredclass=[]
indist=[]
tp=[]
tn=[]
fp=[]
fn=[]

outpredclass=[]
outdist=[]

for i in tqdm(range(len(reals))):
    if reals[i]!=0.0:
        inpredclass.append(fakes[i])
        indist.append(distslisst[i])
        
        if fakes[i]>=0.65:
            tp.append(distslisst[i])
        else:
            fn.append(distslisst[i])
        
    elif reals[i]==0.0:
        outpredclass.append(fakes[i])
        outdist.append(distslisst[i])
        
        if fakes[i]>=0.65:
            fp.append(distslisst[i])
        else:
            tn.append(distslisst[i])


# In[43]:


oness=[]
oerrors=[]

for i in tqdm(range(len(dbins)-1)):
    thisbin=[]
    lowerlim=dbins[i]
    upperlim=dbins[i+1]
    
    for j in range(len(indist)):
        d=indist[j]
        k=inpredclass[j]
        if d>=lowerlim and d<upperlim:
            thisbin.append(k)
    
    oerrors.append(np.std(thisbin))
    oness.append(np.mean(np.array(thisbin)))


# In[44]:


zeross=[]
zerrors=[]

for i in tqdm(range(len(dbins)-1)):
    thisbin=[]
    lowerlim=dbins[i]
    upperlim=dbins[i+1]
    
    for j in range(len(outdist)):
        d=outdist[j]
        k=outpredclass[j]
        if d>=lowerlim and d<upperlim:
            thisbin.append(k)
    zerrors.append(np.std(thisbin))
    zeross.append(np.mean(np.array(thisbin)))


# In[45]:


bcents=0.5 * (dbins[1:] + dbins[:-1])
bintp,_=np.histogram(tp, bins=dbins)
binfp,_=np.histogram(fp, bins=dbins)
bintn,_=np.histogram(tn, bins=dbins)
binfn,_=np.histogram(fn, bins=dbins)


# In[70]:


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.axvline(x=1.0, color='grey', linestyle='--')
ax1.plot(bcents,oness,label="in",color="darkgreen")
ax1.fill_between(bcents, np.array(oness)-np.array(oerrors), np.array(oness)+np.array(oerrors),alpha=0.3,color="darkgreen")
ax1.plot(bcents,zeross,label="out",color="crimson")
ax1.fill_between(bcents, np.array(zeross)-np.array(zerrors), np.array(zeross)+np.array(zerrors),alpha=0.3,color="crimson")
ax1.set_xlabel(r"$R/R_{vir}$")
ax1.set_ylabel("Average weight of particles")
ax1.legend()

ax2.axvline(x=1.0, color='grey', linestyle='--')
ax2.plot(bcents,bintp,label="true positive",marker=".")
ax2.plot(bcents,binfp,label="false positive",marker=".")
ax2.plot(bcents,bintn,label="true negative",marker=".")
ax2.plot(bcents,binfn,label="false negative",marker=".")
ax2.set_yscale('log')
ax2.set_xlabel(r"$R/R_{vir}$")
ax2.set_ylabel("Number of particles")
ax2.legend()
plt.savefig("halo10k_radplot_cnn.jpg")

# In[ ]:

k=len(tp)+len(fp)
n=nums[10000]*len(alldists)

err=abs(k-n)*100/n

print("the error is"+str(err))



# In[ ]:




