#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
from tqdm import tqdm

# In[3]:

predpath="/vol/aibn1078/data1/talokda/nov2023mdls/predictions_UNETR7_other.npy"
idspath="/vol/calvin/data/talokda/new_simulations/id7100_64_512_4.npy"
clss=7


# In[6]:


def reconstruct(outputpath,idpath,classes):
    
    lst=[]
    ids=np.load(idpath,mmap_mode="r")
    preds=np.load(outputpath,mmap_mode="r")
    
    for n in range(classes):
        big=np.zeros(134217728)
        prds=preds[:,n,:,:,:]
        
        for i in tqdm(range(len(ids))):
            k=ids[i].flatten()
            p=prds[i].flatten()
        
            for j in range(len(p)):
                big[int(k[j])]=max([big[int(k[j])],p[j]])
                
        big=big.reshape(512,512,512)
        lst.append(big)
        print(len(lst))
    
    return lst


# In[ ]:


fullthing=reconstruct(predpath,idspath,clss)

fll=np.array(fullthing)

np.save("/vol/aibn1078/data1/talokda/unetrreconstructed7_other.npy",fll)

# In[ ]:
