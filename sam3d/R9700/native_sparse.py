"""Submanifold convolutions for SAM 3D on native Windows ROCm."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


class SparseConvTensor:
    """Store SAM's active coordinates and cache their convolution neighbors."""

    def __init__(self, features, indices, spatial_shape, batch_size, **metadata):
        # SAM passes its feature-scale metadata through the storage constructor.
        self._features = features
        self.indices = indices
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size
        self.neighbors = {}

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace(self, features, indices=None):
        if indices is None:
            output = SparseConvTensor(features, self.indices, self.spatial_shape, self.batch_size)
            output.neighbors = self.neighbors
            return output
        spatial_shape = tuple(indices.amax(0)[1:].tolist())
        return SparseConvTensor(features, indices, tuple(size + 1 for size in spatial_shape),
                                self.batch_size)

    def dense(self):
        values = self.features.new_zeros((self.batch_size, *self.spatial_shape, self.features.shape[-1]))
        values[tuple(self.indices.long().T)] = self.features
        return values.movedim(-1, 1).contiguous()

    def active_neighbors(self, kernel_size, dilation):
        key = (kernel_size, dilation)
        if key not in self.neighbors:
            radius = kernel_size // 2 * dilation
            batch, z, y, x = self.indices.long().T
            z, y, x = z + radius, y + radius, x + radius
            sizes = tuple(int(size) + 2 * radius for size in self.spatial_shape)
            index = self.indices.new_zeros((self.batch_size, *sizes))
            index[batch, z, y, x] = torch.arange(1, len(z) + 1, dtype=index.dtype, device=index.device)
            offsets = range(-radius, radius + 1, dilation)
            self.neighbors[key] = torch.stack(
                [index[batch, z + dz, y + dy, x + dx] for dz, dy, dx in product(offsets, repeat=3)],
                dim=-1,
            )
        return self.neighbors[key]


class SubMConv3d(nn.Module):
    """Use the checkpoint's KRSC weights and keep only active output voxels."""

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True,
                 indice_key=None, algo=None):
        super().__init__()
        if kernel_size not in (1, 3) or not isinstance(dilation, int) or dilation < 1:
            raise ValueError("SAM 3D requires a 1×1×1 or 3×3×3 submanifold convolution.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.weight = nn.Parameter(torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight)

    def forward(self, data):
        if self.kernel_size == 1:
            # spconv's 1x1 fast path stores the matrix in input/output order.
            weight = self.weight.reshape(self.in_channels, self.out_channels).T
            return data.replace(F.linear(data.features, weight, self.bias))

        weight = self.weight.flatten(1)
        features = data.features
        if not len(features):
            return data.replace(features.new_empty((0, self.out_channels)))
        features = torch.cat((features.new_zeros((1, self.in_channels)), features))
        neighbors = data.active_neighbors(self.kernel_size, self.dilation)
        # Bound the temporary gather matrix independent of the object size.
        chunk_size = max(1, (32 * 1024**2) // (weight.shape[1] * features.element_size()))
        output = [
            F.linear(features[chunk.long()].flatten(1), weight, self.bias)
            for chunk in neighbors.split(chunk_size)
        ]
        return data.replace(torch.cat(output, dim=0))
