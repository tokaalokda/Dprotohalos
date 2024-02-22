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


# In[3]:


class CustomDataset(Dataset):
    def __init__(self, input_file, output_file):
        self.input_data = np.load(input_file, mmap_mode="r")
        self.output_data = np.load(output_file, mmap_mode="r")

    def __len__(self):
        return len(self.input_data)

    def __getitem__(self, idx):
        # Calculate the end index of the batch
        end_idx = idx + batch_size

        # Get a batch of input and output data
        input_batch = self.input_data[idx:end_idx]
        output_batch = self.output_data[idx:end_idx]

        return input_batch, output_batch

# Paths to your input and output files
input_file = '/vol/calvin/data/talokda/new_simulations/x5100_64_512_123.npy'
output_file = '/vol/calvin/data/talokda/new_simulations/y5chan100_64_512_123.npy'

# Create a custom dataset
custom_dataset = CustomDataset(input_file, output_file)

# Split the indices for training and validation
train_indices, val_indices = train_test_split(range(len(custom_dataset)), test_size=0.15, random_state=42)

# Create DataLoader instances for training and validation sets
batch_size = 32
train_loader = DataLoader(custom_dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices))
val_loader = DataLoader(custom_dataset, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(val_indices))


# In[4]:


#device = torch.device("cuda:0")
num_heads = 10
embed_dim= 512

model = UNETR(img_shape=(64,64,64), input_dim=1, output_dim=5,
                embed_dim=embed_dim, patch_size=16, num_heads=num_heads,
                ext_layers=[3, 6, 9, 12], norm='instance',
                base_filters=10,
                dim_linear_block=2048)


# In[10]:


loss_function = DiceCELoss(to_onehot_y=False, sigmoid=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

max_epochs = 180
val_interval = 5
best_metric = -1
best_metric_epoch = -1
epoch_loss_values = []

# Define loss_function, optimizer, max_epochs, val_interval, best_metric, best_metric_epoch, epoch_loss_values as before

# Define empty lists to store accuracy values
train_accuracy_values = []
val_accuracy_values = []

# Initialize a variable to store the best model's state dict
best_model_state_dict = None

for epoch in range(max_epochs):
    print(f"epoch {epoch + 1}/{max_epochs}")
    model.train()
    epoch_loss = 0
    step = 0
    for batch_data in train_loader:
        step += 1
        inputs, labels = (
            batch_data[0],
            batch_data[1],
        )
        optimizer.zero_grad()
        outputs = model(inputs)

        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        
    epoch_loss /= step
    epoch_loss_values.append(epoch_loss)
    print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")

    if (epoch + 1) % val_interval == 0:
        model.eval()  # Switch to evaluation mode
        with torch.no_grad():
            # Calculate training accuracy
            train_correct = 0
            train_total = 0
            for batch_data in train_loader:
                inputs, labels = (
                    batch_data[0],
                    batch_data[1],
                )
                outputs = model(inputs)
                predicted = (outputs > 0.5).float()
                train_correct += (predicted == labels).sum().item()
                train_total += labels.numel()
            train_accuracy = train_correct / train_total
            train_accuracy_values.append(train_accuracy)

            # Calculate validation accuracy and loss
            val_correct = 0
            val_total = 0
            val_loss = 0
            for batch_data in val_loader:
                inputs, labels = (
                    batch_data[0],
                    batch_data[1],
                )
                outputs = model(inputs)
                predicted = (outputs > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.numel()
                val_loss += loss_function(outputs, labels).item()
            val_accuracy = val_correct / val_total
            val_accuracy_values.append(val_accuracy)
            val_avg_loss = val_loss / len(val_loader)

            # Save the best model based on validation accuracy
            if val_accuracy > best_metric:
                best_metric = val_accuracy
                best_metric_epoch = epoch + 1
                best_model_state_dict = model.state_dict()

            print(
                f"Validation accuracy: {val_accuracy:.4f}, Validation loss: {val_avg_loss:.4f}"
            )

# Save the best model's state dict
if best_model_state_dict:
    torch.save(best_model_state_dict, "UNETR_best_model.pth")

# Plotting loss and accuracy side by side
plt.figure(figsize=(14, 6))

# Plotting loss
plt.subplot(1, 2, 1)
plt.plot(epoch_loss_values, label="Training Loss")
plt.plot(range(val_interval - 1, max_epochs, val_interval), val_accuracy_values, label="Validation Accuracy", marker='o')
plt.xlabel("Epochs")
plt.ylabel("Loss / Accuracy")
plt.legend()

# Plotting accuracy
plt.subplot(1, 2, 2)
plt.plot(train_accuracy_values, label="Training Accuracy")
plt.plot(range(val_interval - 1, max_epochs, val_interval), val_accuracy_values, label="Validation Accuracy", marker='o')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

# Adjust layout
plt.tight_layout()

# Save the plot
plt.savefig("UNETR_loss_accuracy_plot.png")

# Show the plot
plt.show()


