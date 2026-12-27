"""Learnable multi-level Haar wavelet transform, used to make the training images coarse at first.

The DWT splits an image into one low-frequency and three high-frequency subbands; applying it again to the
low-frequency subband gives the next level. All filters are frozen. Only alpha, which scales the high-pass
analysis filter, is learned: it starts at 0 (no high frequencies, a coarse image), and the wavelet loss pushes
it toward perfect reconstruction (alpha = 1, the original image).
"""
import torch
import torch.nn.functional as F


def _conv(a, b):
    """Full convolution of two 1D filters."""
    return F.conv1d(a[None, None], b.flip(0)[None, None], padding=len(b) - 1)[0, 0]


class LearnableWavelet(torch.nn.Module):
    def __init__(self, levels=2):
        super().__init__()
        self.levels = levels
        self.alpha = torch.nn.Parameter(torch.zeros(()))
        self.register_buffer("low", torch.tensor([1.0, 1.0]) / 2 ** 0.5)
        self.register_buffer("high", torch.tensor([1.0, -1.0]) / 2 ** 0.5)

    def _filters(self, high):
        """The four 2D filters (LL and the three high-frequency subbands) for each of the 3 colour channels."""
        bank = [torch.outer(a, b) for a in (self.low, high) for b in (self.low, high)]
        return torch.stack(bank).unsqueeze(1).repeat(3, 1, 1, 1)

    def forward(self, image):
        """3,H,W image -> DWT with the scaled high-pass filter -> inverse DWT -> 3,H,W image."""
        ll, pyramid = image[None], []
        for _ in range(self.levels):
            h, w = ll.shape[-2:]
            ll = F.pad(ll, (0, w % 2, 0, h % 2), mode="replicate")
            bands = F.conv2d(ll, self._filters(self.alpha * self.high), stride=2, groups=3).unflatten(1, (3, 4))
            ll = bands[:, :, 0]
            pyramid.append((bands[:, :, 1:], h, w))
        for hf, h, w in reversed(pyramid):
            bands = torch.cat([ll.unsqueeze(2), hf], 2).flatten(1, 2)
            ll = F.conv_transpose2d(bands, self._filters(self.high), stride=2, groups=3)[..., :h, :w]
        return ll[0]

    def loss(self):
        """Perfect-reconstruction loss: distortion + alias cancellation. Zero at alpha = 1."""
        low, high = self.low, self.alpha * self.high.flip(0)  # analysis filters in convolution order
        sign = low.new_tensor([1.0, -1.0])                    # H(z) -> H(-z)
        distortion = _conv(low, self.low) + _conv(high, self.high) - low.new_tensor([0.0, 2.0, 0.0])
        alias = _conv(low * sign, self.low) + _conv(high * sign, self.high)
        return distortion.square().sum() + alias.square().sum()
