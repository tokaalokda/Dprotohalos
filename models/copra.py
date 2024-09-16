#!/usr/bin/env python
# coding: utf-8

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
from tensorflow.keras import layers
from tensorflow.keras import activations
from tensorflow.keras import Sequential
from tensorflow.keras.models import Model
from keras.preprocessing.image import ImageDataGenerator
from keras.initializers import glorot_uniform
from tensorflow.keras.layers import *
import numpy as np
import h5py
import math
import matplotlib.pyplot as plt


# Paths of the training inputs (x) and outputs (y)
x_path="x5100_64_512_123.npy"
y_path="y5chan100_64_512_123.npy"

# Defining the Dice loss function
def dice_coefficient(y_true, y_pred, smooth=1e-5):
    intersection = K.sum(K.abs(y_true * y_pred), axis=(1, 2, 3))
    union = K.sum(y_true, axis=(1, 2, 3)) + K.sum(y_pred, axis=(1, 2, 3))
    dice = K.mean((2.0 * intersection + smooth) / (union + smooth), axis=0)
    return dice

def dice_loss(y_true, y_pred):
    loss = 1 - dice_coefficient(y_true, y_pred)
    return loss

#--------------------------------------------------------------------------
# Defining the V-Net architecture

#1. Convolutional block, which would be included in each level
def conv_block(input_mat,num_filters,kernel_size,batch_norm):
    X = Conv3D(num_filters,kernel_size=(kernel_size,kernel_size,kernel_size),strides=(1,1,1),padding='same')(input_mat)
    
    if batch_norm:
        X = BatchNormalization()(X)
  
    X = Activation('relu')(X)

    X = Conv3D(num_filters,kernel_size=(kernel_size,kernel_size,kernel_size),strides=(1,1,1),padding='same')(X)
    if batch_norm:
        X = BatchNormalization()(X)
  
    X = Activation('relu')(X)
    
    X = add([input_mat,X]);
  
    return X

#2. Defining the full V-net. Based on (https://www.kaggle.com/code/mudavathbhanuprakash/vnet-with-attention-total-loss)

def Vnet_3d(input_img, n_filters = 10, dropout = 0.6, batch_norm = True):

    c1 = Conv3D(n_filters,kernel_size = (5,5,5) , strides = (1,1,1) , padding='same',activation="relu")(input_img)

    c2 = Conv3D(n_filters*2,kernel_size = (2,2,2) , strides = (2,2,2) , padding = 'same',activation="relu" )(c1)

    c3 = conv_block(c2 , n_filters*2,5,True)

    p3 = Conv3D(n_filters*4,kernel_size = (2,2,2) , strides = (2,2,2), padding = 'same',activation="relu")(c3)
    p3 = Dropout(dropout)(p3)

    c4 = conv_block(p3, n_filters*4,5,True)
    p4 = Conv3D(n_filters*8,kernel_size = (2,2,2) , strides = (2,2,2) , padding='same',activation="relu")(c4)
    p4 = Dropout(dropout)(p4)

    c5 = conv_block(p4, n_filters*8,5,True)
    p6 = Conv3D(n_filters*16,kernel_size = (2,2,2) , strides = (2,2,2) , padding='same',activation="relu")(c5)
    p6 = Dropout(dropout)(p6)

    p7 = conv_block(p6,n_filters*16,5,True)

    u6 = Conv3DTranspose(n_filters*8, (2,2,2), strides=(2, 2, 2), padding='same',activation="relu")(p7);
    u6 = concatenate([u6,c5]);
    c7 = conv_block(u6,n_filters*16,5,True)
    c7 = Dropout(dropout)(c7)
    u7 = Conv3DTranspose(n_filters*4,(2,2,2),strides = (2,2,2) , padding= 'same',activation="relu")(c7);


    u8 = concatenate([u7,c4]);
    c8 = conv_block(u8,n_filters*8,5,True)
    c8 = Dropout(dropout)(c8)
    u9 = Conv3DTranspose(n_filters*2,(2,2,2),strides = (2,2,2) , padding= 'same',activation="relu")(c8);

    u9 = concatenate([u9,c3]);
    c9 = conv_block(u9,n_filters*4,5,True)
    c9 = Dropout(dropout)(c9)
    u10 = Conv3DTranspose(n_filters,(2,2,2),strides = (2,2,2) , padding= 'same',activation="relu")(c9);

    u10 = concatenate([u10,c1]);
    c10 = Conv3D(n_filters*2,kernel_size = (5,5,5),strides = (1,1,1) , padding = 'same',activation="relu")(u10);
    c10 = Dropout(dropout)(c10)
    c10 = add([c10,u10]);

    outputs = Conv3D(5, (1,1,1), activation='softmax')(c10)

    model = Model(inputs=input_img, outputs=outputs)

    return model

# Creating an instance of the V-Net model
IMG_SIZE=64
input_layer = layers.Input((64,IMG_SIZE, IMG_SIZE, 1))
model = Vnet_3d(input_layer)

# Compiling the model with the loss function and an Adam optimizer
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4),
              loss=dice_loss,metrics = ['accuracy',tf.keras.metrics.MeanIoU(num_classes=5)])

model.summary()
#----------------------------------------------------------------------------
#Defining a data generator class to load the data during training
class DataGenerator:
    def __init__(self, input_file, output_file, batch_size, validation_split=0.15):
        self.input_file = input_file
        self.output_file = output_file
        self.batch_size = batch_size
        self.validation_split = validation_split

        # Load input and output data
        self.input_data = np.load(self.input_file,mmap_mode="r")
        self.output_data = np.load(self.output_file,mmap_mode="r")

        # Calculate the number of training and validation samples
        self.num_samples = len(self.input_data)
        self.num_train_samples = int(self.num_samples * (1 - self.validation_split))
        self.num_val_samples = self.num_samples - self.num_train_samples

        # Shuffle the data indices
        self.indices = np.random.permutation(self.num_samples)
        self.train_indices = self.indices[:self.num_train_samples]
        self.val_indices = self.indices[self.num_train_samples:]

        # Initialize the current indices for training and validation
        self.current_train_index = 0
        self.current_val_index = 0

    def get_batch(self, indices):
        batch_input = self.input_data[indices]
        batch_output = self.output_data[indices]
        return batch_input, batch_output

    def generate_train_batch(self):
        while True:
            if self.current_train_index >= self.num_train_samples:
                self.current_train_index = 0
                np.random.shuffle(self.train_indices)
            batch_indices = self.train_indices[self.current_train_index:self.current_train_index + self.batch_size]
            self.current_train_index += self.batch_size
            batch_input, batch_output = self.get_batch(batch_indices)
            yield batch_input, batch_output

    def generate_val_batch(self):
        while True:
            if self.current_val_index >= self.num_val_samples:
                self.current_val_index = 0
            batch_indices = self.val_indices[self.current_val_index:self.current_val_index + self.batch_size]
            self.current_val_index += self.batch_size
            batch_input, batch_output = self.get_batch(batch_indices)
            yield batch_input, batch_output
#--------------------------------------------------------------------------------
# Setting up training parameters and creating an instance of the data generator.
batch_size = 64
validation_split = 0.1
data_generator = DataGenerator(x_path, y_path, batch_size, validation_split)
train_generator = data_generator.generate_train_batch()
val_generator = data_generator.generate_val_batch()
num_train_steps = data_generator.num_train_samples // batch_size
num_val_steps = data_generator.num_val_samples // batch_size
num_epochs=150
#---------------------------------------------------------------------------------
# Training the model and saving the training history
history=model.fit(train_generator, steps_per_epoch=num_train_steps,epochs=num_epochs,
                  validation_data=val_generator, validation_steps=num_val_steps,
                  callbacks=[keras.callbacks.ModelCheckpoint('v5class_best_model.h5',
                                                             monitor='val_accuracy',verbose=1,
                                                             save_best_only=True, mode='max')])

for i, acc in enumerate(history.history['accuracy']):
    print("Epoch {}: Training Accuracy = {:.2f}, Validation Accuracy = {:.2f}".format(i+1, acc, history.history['val_accuracy'][i]))
#---------------------------------------------------------------------------------
#Post-training:
# 1. Obtaining training and validation loss and accuracy
train_losses = history.history['loss']
val_losses = history.history['val_loss']
train_accuracies = history.history['accuracy']
val_accuracies = history.history['val_accuracy']
epochs = np.arange(1, len(train_losses) + 1)

# 2. Plotting the learning curves with loss and accuracy, side by side.
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_losses, label='Training Loss')
plt.plot(epochs, val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracies, label='Training Accuracy')
plt.plot(epochs, val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.savefig('5class_learning_curves.png')
plt.close()
