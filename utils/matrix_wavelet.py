"""AutoOpti3DGS (ICCV Workshop 2025): one-level Haar wavelet transform written as matrix multiplications.

    LL = L0 X L1^T,  LH = L0 X H1^T,  HL = H0 X L1^T,  HH = H0 X H1^T
    X' = L0^T LL L1 + L0^T LH H1ref + H0ref^T HL L1 + H0ref^T HH H1ref

Every row of the high-pass matrices H0 (vertical) and H1 (horizontal) is its own learnable filter. They start at
zero, so X' is a coarse image, and the wavelet loss pulls them toward the Haar matrices H0ref and H1ref, which give
the original image back. Everything else is frozen. If a side of the image is odd, its last row or column has no
low-pass filter and starts dark.
"""
import torch


class DWT(torch.autograd.Function):
    """The forward transform, with hand-derived gradients for H0 and H1 (Eq. 4 of the paper)."""

    @staticmethod
    def forward(ctx, X, L0, L1, H0, H1, mask0, mask1):
        ctx.save_for_backward(X, L0, L1, H0, H1, mask0, mask1)
        low, high = L0 @ X, H0 @ X
        return low @ L1.t(), low @ H1.t(), high @ L1.t(), high @ H1.t()

    @staticmethod
    def backward(ctx, dLL, dLH, dHL, dHH):
        # summed over the colour channels; the masks keep only the two filter values of each row
        X, L0, L1, H0, H1, mask0, mask1 = ctx.saved_tensors
        dH0 = ((dHL @ L1 + dHH @ H1) @ X.transpose(-2, -1)).sum(0) * mask0
        dH1 = ((dLH.transpose(-2, -1) @ L0 + dHH.transpose(-2, -1) @ H0) @ X).sum(0) * mask1
        return None, None, None, dH0, dH1, None, None  # the training image needs no gradient


def haar_matrices(n):
    """Low-pass and high-pass Haar matrices for a side of n pixels."""
    s = 2 ** -0.5
    low, high = torch.zeros(n // 2, n), torch.zeros(n - n // 2, n)
    for i in range(n // 2):
        low[i, 2 * i:2 * i + 2] = torch.tensor([s, s])
    for i in range(n - n // 2):
        high[i, 2 * i:2 * i + 2] = torch.tensor([s, -s])[:n - 2 * i]
    return low, high


class MatrixWavelet(torch.nn.Module):
    def __init__(self, height, width):
        super().__init__()
        for i, n in enumerate((height, width)):
            low, high = haar_matrices(n)
            self.register_buffer(f"L{i}", low)
            self.register_buffer(f"H{i}_ref", high)
            self.register_buffer(f"mask{i}", (high != 0).float())
        self.H0 = torch.nn.Parameter(torch.zeros_like(self.H0_ref))
        self.H1 = torch.nn.Parameter(torch.zeros_like(self.H1_ref))

    def forward(self, image):
        """3,H,W image -> DWT with the learned high-pass filters -> inverse DWT -> 3,H,W image."""
        LL, LH, HL, HH = DWT.apply(image, self.L0, self.L1, self.H0, self.H1, self.mask0, self.mask1)
        return self.L0.t() @ (LL @ self.L1 + LH @ self.H1_ref) + self.H0_ref.t() @ (HL @ self.L1 + HH @ self.H1_ref)

    def loss(self, render, image):
        """Distance of H0 and H1 to Haar (Eq. 5), weighted by how far the HH subband of the render is from that of
        the original image (Eq. 7)."""
        hh_render, hh_image = (self.H0_ref @ x @ self.H1_ref.t() for x in (render, image))
        weight = (hh_render - hh_image).abs().sum() / (hh_image.abs().sum() + 1e-8)
        return weight * ((self.H0 - self.H0_ref).square().mean() + (self.H1 - self.H1_ref).square().mean())
