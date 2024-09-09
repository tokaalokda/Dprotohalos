#!/usr/bin/env python
# coding: utf-8

from self_attention_cv import UNETR
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
import torch.nn as nn
from monai.losses import DiceLoss, DiceCELoss
import matplotlib.pyplot as plt
from tqdm import tqdm
#------------------------------------------------------------------
# Defining a custom dataset, which will load our saved examples
# of the inputs and outputs (labels/targets)
class CustomDataset(Dataset):
    def __init__(self, input_file, output_file, split='train', validation_split=0.1):
        self.input_data = np.load(input_file)
        self.output_data = np.load(output_file)
        
        if split == 'train':
            split_index = int(len(self.input_data) * (1 - validation_split))
            self.input_data = self.input_data[:split_index]
            self.output_data = self.output_data[:split_index]
        elif split == 'val':
            split_index = int(len(self.input_data) * (1 - validation_split))
            self.input_data = self.input_data[split_index:]
            self.output_data = self.output_data[split_index:]
        
    def __len__(self):
        return len(self.input_data)
    
    def __getitem__(self, idx):
        input_sample = np.expand_dims(self.input_data[idx], axis=0)
        output_sample = self.output_data[idx]

        output_sample = np.transpose(output_sample, (3, 0, 1, 2))
        
        return torch.tensor(input_sample, dtype=torch.float32), torch.tensor(output_sample, dtype=torch.float32)

# Paths to the inputs and the labels (outputs)
input_file = 'x7chan100_64_512_123new.npy'
output_file = 'y7chan100_64_512_123new.npy'
custom_dataset = CustomDataset(input_file, output_file)

# train-validation split of indices
train_indices, val_indices = train_test_split(range(len(custom_dataset)), test_size=0.1, random_state=42)

# Setting the batch size, and creating the data loaders for
# Training and validation sets
batch_size = 4
train_loader = DataLoader(custom_dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))
val_loader = DataLoader(custom_dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(val_indices))

# Setting the computing device to GPU if it's available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#------------------------------------------------------------------------

# UNETR model, with a custom number of Transformer heads, base number of filters,
# and an embedding-space dimension of 512. The model's class is called from the
#self-attention-cv (https://github.com/The-AI-Summer/self-attention-cv) library.

num_heads = 14
embed_dim= 512

model = UNETR(img_shape=(64,64,64), input_dim=1, output_dim=7,
                embed_dim=embed_dim, patch_size=16, num_heads=num_heads,
                ext_layers=[3, 6, 9, 12], norm='instance',
                base_filters=14,
                dim_linear_block=2048).to(device)

# Defining the loss function, as loaded from the MONAI library
loss_function = DiceCELoss(to_onehot_y=False, sigmoid=True)

#-------------------------------------------------------------------------

#Setting training parameters
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
max_epochs = 180
val_interval = 1
best_metric = -1
best_metric_epoch = -1

# Placeholder lists for training and validation loss
epoch_loss_values = []
val_loss_values=[]

# Placeholder lists for storing training and validation accuracies
train_accuracy_values = []
val_accuracy_values = []

#Placeholder for the best model
best_model_state_dict = None

#-------------------------------------------------------------------------

#Training loop, with a progress bar for each epoch, and saving the best model.
for epoch in range(max_epochs):
    print(f"epoch {epoch + 1}/{max_epochs}")
    model.train()
    epoch_loss = 0
    step = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}", leave=False)

    for batch_data in progress_bar:
        step += 1
        inputs, labels = (
            batch_data[0].to(device),
            batch_data[1].to(device),
            )
        optimizer.zero_grad()
        outputs = model(inputs)

        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})

    epoch_loss /= step
    epoch_loss_values.append(epoch_loss)

    if (epoch + 1) % val_interval == 0:
        model.eval()
        with torch.no_grad():
            # Training loss and accuracy
            train_correct = 0
            train_total = 0
            for batch_data in tqdm(train_loader, desc="Training Accuracy", leave=False):
                inputs, labels = (
                    batch_data[0].to(device),
                    batch_data[1].to(device),
                )
                outputs = model(inputs)
                predicted = (outputs > 0.5).float()
                train_correct += (predicted == labels).sum().item()
                train_total += labels.numel()
            train_accuracy = train_correct / train_total
            train_accuracy_values.append(train_accuracy)

            # Validation loss and accuracy
            val_correct = 0
            val_total = 0
            val_loss = 0
            for batch_data in tqdm(val_loader, desc="Validation Accuracy", leave=False):
                inputs, labels = (
                    batch_data[0].to(device),
                    batch_data[1].to(device),
                )
                outputs = model(inputs)
                predicted = (outputs > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.numel()
                val_loss += loss_function(outputs, labels).item()
            val_accuracy = val_correct / val_total
            val_accuracy_values.append(val_accuracy)
            val_avg_loss = val_loss / len(val_loader)
            val_loss_values.append(val_avg_loss)

            # Saving the best model if it has a better validation accuracy
            if val_accuracy > best_metric:
                best_metric = val_accuracy
                best_metric_epoch = epoch + 1
                best_model_state_dict = model.state_dict()

            print(f"Validation accuracy: {val_accuracy:.4f}, Validation loss: {val_avg_loss:.4f}")

#---------------------------------------------------------------------------------------
# Post-training:
# 1. saving the best model to the disk
if best_model_state_dict:
    torch.save(best_model_state_dict, "UNETR_7chan_best_model_new.pth")

# 2. two-panel plot of loss and accuracy
plt.figure(figsize=(7, 3))
plt.subplot(1, 2, 1)
plt.plot(epoch_loss_values, label="Training Loss")
plt.plot(range(val_interval - 1, max_epochs, val_interval), val_loss_values, label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(train_accuracy_values, label="Training Accuracy")
plt.plot(range(val_interval - 1, max_epochs, val_interval), val_accuracy_values, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()

# Save the figure
plt.savefig("UNETR_7chan_loss_accuracy_plot_new.png")


