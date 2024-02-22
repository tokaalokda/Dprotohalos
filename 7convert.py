#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt


# In[2]:

y1=np.load("/vol/aibn1078/data1/talokda/y7chan100_64_512_1fixed.npy")
y2=np.load("/vol/aibn1078/data1/talokda/y7chan100_64_512_2new.npy")
y3=np.load("/vol/aibn1078/data1/talokda/y7chan100_64_512_3new.npy")

x1=np.load("/vol/calvin/data/talokda/new_simulations/x7100_64_512_1.npy")
x2=np.load("/vol/aibn1078/data1/talokda/x100_512_64_2new.npy")
x3=np.load("/vol/aibn1078/data1/talokda/x100_512_64_3new.npy")

# In[ ]:

y=np.concatenate((y1,y2,y3),axis=0)
x=np.concatenate((x1,x2,x3),axis=0)
# In[ ]:


#np.save("/vol/calvin/data/talokda/new_simulations/x5100_64_512_123.npy",x)
np.save("/vol/aibn1078/data1/talokda/y7chan100_64_512_123new.npy",y)
np.save("/vol/aibn1078/data1/talokda/x7chan100_64_512_123new.npy",x)
