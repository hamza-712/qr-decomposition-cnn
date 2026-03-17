# QR Decomposition Convolutional Layer — Custom Architecture

**File:** `Untitled12.ipynb`

## Overview
Novel deep learning architecture implementing a custom `QRConv2D` layer where convolutional weights are parameterized by QR decomposition (orthogonal Q × upper-triangular R matrices) with constrained gradient updates.

## Key Details
- **Custom Layer:** `QRConv2D` — weights factored as Q (orthogonal) and R (upper-triangular)
- **Constraint:** Custom `update_qr_layers` gradient update to maintain QR structure
- **Benchmarks:** MNIST and CIFAR-10

## Results
| Dataset | QRNet | StandardNet |
|---------|-------|-------------|
| MNIST | Converges well | Converges well |
| CIFAR-10 | 49.54% | 69.29% |

## Key Finding
QR-constrained layers converge well on simple datasets (MNIST) but show reduced performance on complex datasets (CIFAR-10), suggesting the orthogonality constraint limits representational capacity for harder tasks — an interesting research trade-off between stability and expressiveness.
