#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import activations
from tensorflow.keras import Sequential
import numpy as np
import pandas as pd
import pynbody
import math


# In[2]:


def dataprep(halopath,particlepath,icpath):
    
    haloes=pd.read_csv(halopath,delimiter="\t",usecols=range(0,43))
    particles=np.loadtxt(particlepath,skiprows=1)
    ic = pynbody.load(icpath)
    
    masslist=haloes["Mvir(4)"]
    x=ic["rho"]/np.mean(ic["rho"])
    y=0*ic["rho"]
    
    l=0

    for i in range(len(particles)):
        if particles[i,1]==1.0:
            y[int(particles[i,0])]=np.log10(masslist[l])
        else:
            l+=1
    k=(int(math.ceil(x.shape[0])**(1/3)))+1
    x=x.reshape(k,k,k)
    y=y.reshape(k,k,k)
    
    return x,y


# In[97]:


halopathtrain="/vol/porciani2/data1/emiliord/accretion/data/box50_512/groups/dm/gdgt_061.AHF_halos"
particlepathtrain="/vol/porciani2/data1/emiliord/accretion/data/box50_512/groups/dm/gdgt_061.AHF_particles"
icpathtrain="/vol/porciani2/data1/emiliord/accretion/data/box50_512/init_cond/ics_gadget_512.dat"

halopathval="/vol/porciani2/data1/emiliord/accretion/data/box50_256/groups/dm/gdgt_061.AHF_halos"
particlepathval="/vol/porciani2/data1/emiliord/accretion/data/box50_256/groups/dm/gdgt_061.AHF_particles"
icpathval="/vol/porciani2/data1/emiliord/accretion/data/box50_256/init_cond/ics_gadget_256.dat"


# In[98]:


xtrain,ytrain=dataprep(halopathtrain,particlepathtrain,icpathtrain)
xval,yval=dataprep(halopathval,particlepathval,icpathval)


# In[24]:


np.savetxt("512simx.csv", xtrain.reshape(int(512**3)), delimiter=",")
np.savetxt("512simy.csv", ytrain.reshape(int(512**3)), delimiter=",")
np.savetxt("256simx.csv", xval.reshape(int(256**3)), delimiter=",")
np.savetxt("256simy.csv", yval.reshape(int(256**3)), delimiter=",")


# In[2]:


xtrain=np.loadtxt("512simx.csv")
ytrain=np.loadtxt("512simy.csv")
xval=np.loadtxt("256simx.csv")
yval=np.loadtxt("256simy.csv")


# In[3]:


def generate_bin(ys):
    yret=[]
    for i in range(len(ys)):
        if ys[i]!=0.0:
            yret.append(1.0)
        else:
            yret.append(0.0)
            
    return yret


# In[4]:


binvalstrain=generate_bin(ytrain)
binvalsval=generate_bin(yval)


# In[24]:


class ResidualBlock3D(layers.Layer):
    def __init__(self, filters, kernel_size):
        super(ResidualBlock3D, self).__init__()
        self.filters = filters
        self.kernel_size = kernel_size
        self.conv1 = layers.Conv3D(filters, kernel_size, padding='same')
        self.bn1 = layers.BatchNormalization()
        self.elu1 = layers.ELU()
        self.conv2 = layers.Conv3D(filters, kernel_size, padding='same')
        self.bn2 = layers.BatchNormalization()

    def call(self, inputs):
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.elu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = layers.add([inputs, x])
        return layers.ELU()(x)


# In[30]:


k=64**3
input_shape=(64,64,64,1)
#num_classes=6

model=Sequential()
model.add(layers.Input(shape=input_shape))
model.add(layers.Conv3D(8,kernel_size=(1,1,1),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(4,4,4),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(4,4,4),activation="elu"))
model.add(layers.AveragePooling3D(pool_size=(2,2,2)))
model.add(layers.Conv3D(8,kernel_size=(1,1,1),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(1,1,1),activation="elu"))

model.add(ResidualBlock3D(8, kernel_size=(3, 3, 3)))

model.add(layers.Conv3D(8,kernel_size=(4,4,4),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(2,2,2),activation="elu"))
model.add(layers.AveragePooling3D(pool_size=(2,2,2)))
model.add(layers.Conv3D(8,kernel_size=(4,4,4),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(1,1,1),activation="elu"))
model.add(layers.Conv3D(8,kernel_size=(4,4,4),activation="elu"))
model.add(layers.AveragePooling3D(pool_size=(4,4,4)))
model.add(layers.Dropout(0.5))
model.add(layers.Flatten())
model.add(layers.Dense(k, activation='softmax'))

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Print the model summary
model.summary()


# In[32]:


xtrain=xtrain.reshape(512,512,512)
ytrain=ytrain.reshape(512,512,512)
xval=xval.reshape(256,256,256)
yval=yval.reshape(256,256,256)


mytrain=np.mean(ytrain)
ytrainn=ytrain/mytrain


myval=np.mean(yval)
yvall=yval/myval


x1,y1=slasher(xtrain,(64,64,64)),slasher(ytrainn,(64,64,64))
x2,y2=slasher(xval,(64,64,64)),slasher(yvall,(64,64,64))

x1=np.array(x1)
x2=np.array(x2)
y1[i]=(np.array(y1)).reshape(int(64**3))
y2[i in range(len)]=(np.array(y2)).reshape(int(64**3))

print(x1.shape, y1.shape, x2.shape, y2.shape)


# In[29]:


# Define the ModelCheckpoint callback
checkpoint = keras.callbacks.ModelCheckpoint('best_model.h5', monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')

# Train the model with the callback
history = model.fit(x1, y1,batch_size=1, epochs=100, validation_data=(x2, y2), callbacks=[checkpoint])

# Print the training and validation accuracy for each epoch
for i, acc in enumerate(history.history['accuracy']):
    print("Epoch {}: Training Accuracy = {:.2f}, Validation Accuracy = {:.2f}".format(i+1, acc, history.history['val_accuracy'][i]))


# In[ ]:


from tensorflow.keras.layers import Conv3D, MaxPooling3D, Flatten, Dense

# Define the CNN architecture
k=512*512*512

model = tf.keras.Sequential([
    Conv3D(16, kernel_size=(3,3,3), activation='relu', input_shape=(512,512,512,1)),
    MaxPooling3D(pool_size=(2,2,2)),
    Conv3D(32, kernel_size=(3,3,3), activation='relu'),
    MaxPooling3D(pool_size=(2,2,2)),
    Flatten(),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(512, activation='relu'),
    Dense(k, activation='linear')
])

# Compile the model with an appropriate optimizer and loss function
model.compile(optimizer='adam', loss='binary_crossentropy',metrics=['accuracy'])

model.summary()


# In[ ]:


# Define the ModelCheckpoint callback
checkpoint = keras.callbacks.ModelCheckpoint('best_model.h5', monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')

# Train the model with the callback
history = model.fit(x, y,batch_size=1, epochs=100, validation_data=(xval, yval), callbacks=[checkpoint])

# Print the training and validation accuracy for each epoch
for i, acc in enumerate(history.history['accuracy']):
    print("Epoch {}: Training Accuracy = {:.2f}, Validation Accuracy = {:.2f}".format(i+1, acc, history.history['val_accuracy'][i]))


# In[9]:


def slasher(cube,small_shape):
    tensor=cube
    tensor_dim=cube.shape
    small_cube_dim=small_shape
# calculate the number of smaller cubes that can be created along each dimension
    num_cubes_x = tensor_dim[0] // small_cube_dim[0]
    #print(num_cubes_x)
    num_cubes_y = tensor_dim[1] // small_cube_dim[1]
    num_cubes_z = tensor_dim[2] // small_cube_dim[2]

# create a list to store the smaller cubes
    small_cubes = []

# loop through each smaller cube
    for i in range(num_cubes_x):
        for j in range(num_cubes_y):
            for k in range(num_cubes_z):
            # calculate the indices for slicing the larger tensor/cube
                x_start = i * small_cube_dim[0]
                x_end = (i + 1) * small_cube_dim[0]
                y_start = j * small_cube_dim[1]
                y_end = (j + 1) * small_cube_dim[1]
                z_start = k * small_cube_dim[2]
                z_end = (k + 1) * small_cube_dim[2]
            
            # slice the larger tensor/cube to create the smaller cube
                small_cube = tensor[x_start:x_end, y_start:y_end, z_start:z_end]
            
            # add the smaller cube to the list
                small_cubes.append(small_cube)
                
    return small_cubes


# In[5]:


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
                
    return sub_cubes


# In[14]:


binvalstrain=np.array(binvalstrain)
binvalsval=np.array(binvalsval)

xtrain=xtrain.reshape(512,512,512)
ybintrain=binvalstrain.reshape(512,512,512)
xval=xval.reshape(256,256,256)
ybinval=binvalsval.reshape(256,256,256)


#mybintrain=np.mean(binvalstrain)
#ytrainn=ybintrain/mybintrain


#myval=np.mean(binvalsval)
#yvall=ybinval/myval


x1,y1=slasher(xtrain,(128,128,128)),slasher(ybintrain,(64,64,64))
x2,y2=slasher(xval,(32,32,32)),slasher(ybinval,(32,32,32))


# In[15]:


x1=np.array(x1)
x2=np.array(x2)
y1=np.array(y1)
y2=np.array(y2)

print(x1.shape, y1.shape, x2.shape, y2.shape)


# In[15]:


print(min(ytrain.reshape(int(512**3))),max(ytrain.reshape(int(512**3))))


# In[ ]:


xtrain=xtrain.reshape(512,512,512)
ytrain=ytrain.reshape(512,512,512)
xval=xval.reshape(256,256,256)
yval=yval.reshape(256,256,256)


mytrain=np.mean(ytrain)
ytrainn=ytrain/mytrain


myval=np.mean(yval)
yvall=yval/myval


x1,y1=slasher(xtrain,(64,64,64)),slasher(ytrainn,(64,64,64))
x2,y2=slasher(xval,(64,64,64)),slasher(yvall,(64,64,64))

x1=np.array(x1)
x2=np.array(x2)
y1[i]=(np.array(y1)).reshape(int(64**3))
y2[i in range(len)]=(np.array(y2)).reshape(int(64**3))

print(x1.shape, y1.shape, x2.shape, y2.shape)


# In[10]:


binvalstrain=np.array(binvalstrain)
binvalsval=np.array(binvalsval)

xtrain=xtrain.reshape(512,512,512)
ybintrain=binvalstrain.reshape(512,512,512)
xval=xval.reshape(256,256,256)
ybinval=binvalsval.reshape(256,256,256)


#mybintrain=np.mean(binvalstrain)
#ytrainn=ybintrain/mybintrain


#myval=np.mean(binvalsval)
#yvall=ybinval/myval


x1,y1=megaslasher(xtrain,128,32),megaslasher(ybintrain,128,32)
x2,y2=megaslasher(xval,64,16),megaslasher(ybinval,64,16)


# In[11]:


x1=np.array(x1)
x2=np.array(x2)
y1=np.array(y1)
y2=np.array(y2)

print(x1.shape, y1.shape, x2.shape, y2.shape)


# In[12]:


# Define the input shape
input_shape = (None, None, None, 1) # (height, width, depth, channels)

# Define the model
model = tf.keras.Sequential([
    # Encoder
    layers.Conv3D(8, (16, 16, 16), padding='same', input_shape=input_shape),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(8, (16, 16, 16), padding='same', input_shape=input_shape),
    layers.LeakyReLU(alpha=0.5),
    #layers.AveragePooling3D((2, 2, 2)),
    layers.Conv3D(8, (8, 8, 8), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(8, (8, 8, 8), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(8,(4, 4, 4), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(8,(4, 4, 4), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    #layers.AveragePooling3D((4, 4, 4)),
    layers.Conv3D(8, (2, 2, 2), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(8, (2, 2, 2), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(16,(1,1,1), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3D(16, (1,1,1), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    #layers.AveragePooling3D((2, 2, 2)),
    layers.Dropout(0.5),
    
    # Decoder
#    tf.keras.layers.Conv3DTranspose(32, (4, 4, 4), activation='elu', padding='same'),
#    tf.keras.layers.Conv3DTranspose(32, (4, 4, 4), activation='elu', padding='same'),
    #layers.UpSampling3D((2, 2, 2)),
    layers.Conv3DTranspose(16, (1,1,1), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(16,(1,1,1), padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(8,(2,2,2),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(8,(2,2,2),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    #layers.UpSampling3D((2, 2, 2)),
    layers.Conv3DTranspose(8,(4, 4, 4),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(8,(4, 4, 4),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(8,(8, 8, 8),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(8,(8, 8, 8),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    #layers.UpSampling3D((2, 2, 2)),
    layers.Conv3DTranspose(8, (16, 16, 16),padding='same'),
    layers.LeakyReLU(alpha=0.5),
    layers.Conv3DTranspose(1, (16, 16, 16),padding='same'),
    layers.LeakyReLU(alpha=0.5)
])

# Compile the model with an appropriate optimizer and loss function
model.compile(optimizer=keras.optimizers.Adamax(),
              loss=keras.losses.CategoricalCrossentropy(),metrics=['accuracy'])

# Print the summary of the model
model.summary()


# In[ ]:


# Train the model with the callback
history = model.fit(x1, y1, batch_size=1, epochs=200,
                    callbacks=[keras.callbacks.ModelCheckpoint('best_model.h5', monitor='val_accuracy',
                                                               verbose=1,
                                                               save_best_only=True,
                                                               mode='max')],validation_data=(x2,y2))

for i, acc in enumerate(history.history['accuracy']):
    print("Epoch {}: Training Accuracy = {:.2f}, Validation Accuracy = {:.2f}".format(i+1, acc, history.history['val_accuracy'][i]))


# In[ ]:


# Save the model
model.save('trained_model.h5')


# In[ ]:


loaded_model = tf.keras.models.load_model('my_model.h5')

