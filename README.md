arXiv preprint: https://arxiv.org/abs/2508.00049

## Model 1 - COPRA: COnvolutions for PRotohAlo identification
This model is based on the V-net fully-convolutional architecture (Milletari et al., 2016), and it is meant to segment progenitors of dark-matter halos from N-body initial conditions, then further classify them into a number of mass bins.

## Model 2 - VIPR: VIsion transformers for PRotohalo identification.
This model is based on the UNETR architecture (Hatamizadeh et al., 2021), which has a Transformer encoder and a convolutional decoder, and it performs the same task as CPRI, with higher accuracy but a requirement for more training data and computational power.

## Requirements:

### For data preparation and handling:

[pynbody](https://github.com/pynbody/pynbody) (For reading simulation snapshots)

[pylians](https://github.com/franciscovillaescusa/Pylians) (Optional, for density field computation with methods other than CIC).

[numpy](https://github.com/numpy/numpy)

[matplotlib](https://github.com/matplotlib/matplotlib)

### Only for COPRA:
[Tensorflow](https://github.com/tensorflow/tensorflow) (with keras API).

### Only for VIPR:
[self-attention-cv](https://github.com/The-AI-Summer/self-attention-cv)

[pytorch](https://github.com/pytorch/pytorch)

[MONAI](https://github.com/Project-MONAI/MONAI) (Optional, for importing the DICE loss function)


