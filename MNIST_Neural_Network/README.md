# Neural Network from Scratch - MNIST

A two-layer fully connected neural network implemented entirely using NumPy to classify handwritten digits from the MNIST dataset.

## Architecture

- Input layer: 784 neurons (28 × 28 flattened images)
- Hidden layer: 128 neurons with ReLU activation
- Output layer: 10 neurons with Softmax activation

## Implementation

Implemented without deep-learning frameworks:

- One-hot encoding
- He weight initialization
- Forward propagation
- ReLU and Softmax activation functions
- Categorical cross-entropy loss
- Backpropagation using the chain rule
- Numerical gradient checking using finite differences
- Mini-batch stochastic gradient descent

## Training Configuration
```

  Optimizer | Mini-batch SGD 
  Learning rate | 0.1 
  Batch size | 64 
  Epochs | 5 
  Random seed | 0 

```
## Results

**Test accuracy: 96.92%**

Training loss: 0.3731 -> 0.1029

The model was trained and evaluated using the standard MNIST training and test datasets.
https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

## Technologies

- Python
- NumPy
- Matplotlib

## Outputs:

```
epoch 1: loss 0.3731  test acc 0.9359
epoch 2: loss 0.2017  test acc 0.9512
epoch 3: loss 0.1516  test acc 0.9602
epoch 4: loss 0.1228  test acc 0.9602
epoch 5: loss 0.1029  test acc 0.9692
```

