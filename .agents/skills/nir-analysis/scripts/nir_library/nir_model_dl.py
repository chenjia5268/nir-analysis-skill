"""
nir_model_dl.py — Deep Learning models for NIR spectroscopy (1D-CNN, ResNet,
Autoencoder, Transfer Learning).

Provides four neural network architectures built on PyTorch:

  - **1D-CNN**:     3-4 convolutional layers + pooling + fully-connected head
  - **ResNet-1D**:  Residual blocks with skip connections for 1D signals
  - **Autoencoder**: Encoder-decoder for feature learning / anomaly detection
  - **Transfer Learning**: Pretrain encoder via autoencoding, then finetune

Every function and class works with raw numpy arrays.  The ``build_dl_model``
builder dispatches by method name and returns a dictionary with the trained
model, training history and metrics.

All models train on CPU by default and auto-detect GPU if available.
"""

from __future__ import annotations

import copy
import json
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# ── PyTorch (required) ────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, random_split
except ImportError as _e:
    raise ImportError(
        "PyTorch is required for nir-model-dl.  Install with:\n"
        "  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
        "For GPU support (CUDA):\n"
        "  pip install torch torchvision torchaudio\n"
    ) from _e

# ── Import nir_core (canonical data contract) ────────────────────────────
try:  # Package import
    from .nir_core import Spectrum, SpectrumCollection
except ImportError:  # Direct module import for standalone use
    from nir_core import Spectrum, SpectrumCollection


# ═══════════════════════════════════════════════════════════════════════════════
# Device helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _get_device(prefer_gpu: bool = True) -> torch.device:
    """Return the best available device.

    Parameters
    ----------
    prefer_gpu : bool, default ``True``
        If ``True`` and CUDA is available, return ``cuda``.

    Returns
    -------
    torch.device
    """
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = _get_device()


# ═══════════════════════════════════════════════════════════════════════════════
# Predictor wrapper  —  provides .predict() on bare PyTorch modules
# ═══════════════════════════════════════════════════════════════════════════════


class _PredictorWrapper:
    """Wraps a trained ``nn.Module`` so users can call ``.predict(X_numpy)``.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model.
    device : torch.device, optional
        Device for inference.  Defaults to auto-detected.
    """

    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
    ):
        self.model_ = model
        self._device = device or DEVICE
        self.model_.to(self._device)
        self.model_.eval()

    # ── nn.Module passthrough for drop-in compatibility ────────────────────
    def __getattr__(self, name: str):
        """Delegate unknown attribute lookups to the wrapped model."""
        # Avoid infinite recursion during __init__ attribute checks
        if name in ("model_", "_device"):
            raise AttributeError(name)
        return getattr(self.model_, name)

    def __call__(self, *args, **kwargs):
        return self.model_(*args, **kwargs)

    def eval(self):
        self.model_.eval()
        return self

    def train(self, mode: bool = True):
        self.model_.train(mode)
        return self

    def parameters(self, recurse: bool = True):
        return self.model_.parameters(recurse)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        return self.model_.load_state_dict(state_dict, strict=strict, assign=assign)

    def state_dict(self, *args, **kwargs):
        return self.model_.state_dict(*args, **kwargs)

    def to(self, *args, **kwargs):
        self.model_.to(*args, **kwargs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict on new spectral data.

        For **regression / classification** models the output shape is
        ``(n_samples,)``.

        For **autoencoder** models the output shape is ``(n_samples, n_wavelengths)``
        (the reconstructed spectrum).

        Parameters
        ----------
        X : ndarray of shape ``(n_samples, n_wavelengths)``
            Input spectral data.

        Returns
        -------
        y_pred : ndarray
            - Regression/classification: shape ``(n_samples,)``
            - Autoencoder: shape ``(n_samples, n_wavelengths)``
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_t = torch.tensor(X, dtype=torch.float32, device=self._device).unsqueeze(1)
        self.model_.eval()
        with torch.no_grad():
            out = self.model_(X_t)
        pred = out.cpu().numpy()
        # Autoencoder reconstruction: (batch, 1, n_wavelengths) -> (batch, n_wavelengths)
        if pred.ndim == 3 and pred.shape[1] == 1:
            return pred[:, 0, :]
        # Single-output 2D -> 1D, e.g. (batch, 1) -> (batch,)
        if pred.ndim == 2 and pred.shape[1] == 1:
            return pred.ravel()
        # Multi-output / latent codes: keep (batch, n)
        # 1D output: keep as-is
        return pred

    def __repr__(self) -> str:
        return (
            f"_PredictorWrapper(model_={type(self.model_).__name__}, "
            f"device={self._device})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Input validation and preparation
# ═══════════════════════════════════════════════════════════════════════════════


def _validate_spectral_data(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate and standardise spectral input arrays.

    Parameters
    ----------
    X : ndarray of shape ``(n_samples, n_wavelengths)``
    y : ndarray of shape ``(n_samples,)``, optional

    Returns
    -------
    X, y : ndarray
        Validated arrays.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2:
        raise ValueError(
            f"X must be 2-D (n_samples, n_wavelengths), got shape {X.shape}"
        )
    if y is not None:
        y = np.asarray(y, dtype=np.float32).ravel()
        if len(X) != len(y):
            raise ValueError(
                f"X and y must have same number of samples: "
                f"{len(X)} vs {len(y)}"
            )
    return X, y


def _to_torch_tensor(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Convert numpy arrays to PyTorch tensors on the target device.

    The spectral data is reshaped to ``(batch, 1, n_wavelengths)`` for
    Conv1D input.

    Returns
    -------
    If *y* is ``None``, returns a single Tensor ``X_t``.
    Otherwise returns ``(X_t, y_t)``.
    """
    if device is None:
        device = DEVICE
    X_t = torch.tensor(X, dtype=torch.float32, device=device).unsqueeze(1)
    if y is not None:
        y_t = torch.tensor(y, dtype=torch.float32, device=device)
        return X_t, y_t
    return X_t


# ═══════════════════════════════════════════════════════════════════════════════
# 1-D CNN
# ═══════════════════════════════════════════════════════════════════════════════


class CNN1D(nn.Module):
    """1-D Convolutional Neural Network for spectral data.

    Architecture::

        Input (batch, 1, n_wavelengths)
        → [Conv1D(16,k3) → ReLU → MaxPool1D(k2)]
        → [Conv1D(32,k3) → ReLU → MaxPool1D(k2)]
        → [Conv1D(64,k3) → ReLU → AdaptiveAvgPool1D(1)]
        → Flatten → Dropout → FC(128) → ReLU → Dropout → FC(n_outputs)

    Parameters
    ----------
    n_wavelengths : int
        Number of input wavelength points.
    n_outputs : int, default 1
        Number of output units (1 for regression, n_classes for classification).
    dropout : float, default 0.3
        Dropout probability after FC layers.
    """

    def __init__(
        self,
        n_wavelengths: int,
        n_outputs: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_wavelengths = n_wavelengths
        self.n_outputs = n_outputs

        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.fc_layers = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape ``(batch, 1, n_wavelengths)``

        Returns
        -------
        Tensor of shape ``(batch, n_outputs)``
        """
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# ResNet-1D
# ═══════════════════════════════════════════════════════════════════════════════


class BasicBlock1D(nn.Module):
    """Residual block for 1-D signals.

    ``Conv1D → BN → ReLU → Conv1D → BN → (skip) → ReLU``

    Parameters
    ----------
    in_channels : int
    out_channels : int
    stride : int, default 1
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, stride=stride,
            padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        # Shortcut connection (if dimensions change)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels, out_channels, kernel_size=1,
                    stride=stride, bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.shortcut(x)
        out = torch.relu(out)
        return out


class ResNet1D(nn.Module):
    """Residual Network for 1-D spectral data.

    Stacks 4 residual blocks with increasing channels (16→32→64→128)
    followed by global average pooling and a fully-connected head.

    Parameters
    ----------
    n_wavelengths : int
        Number of input wavelength points.
    n_outputs : int, default 1
        Number of output units.
    channels : list of int, optional
        Channel sizes for each block.  Default ``[16, 32, 64, 128]``.
    """

    def __init__(
        self,
        n_wavelengths: int,
        n_outputs: int = 1,
        channels: Optional[List[int]] = None,
    ):
        super().__init__()
        self.n_wavelengths = n_wavelengths
        self.n_outputs = n_outputs
        if channels is None:
            channels = [16, 32, 64, 128]

        # Initial convolution
        self.init_conv = nn.Sequential(
            nn.Conv1d(1, channels[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        # Residual blocks
        blocks = []
        in_ch = channels[0]
        for i, out_ch in enumerate(channels):
            stride = 2 if i > 0 else 1
            blocks.append(BasicBlock1D(in_ch, out_ch, stride=stride))
            in_ch = out_ch

            # Add a second block at this channel size
            blocks.append(BasicBlock1D(out_ch, out_ch, stride=1))

        self.res_blocks = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(channels[-1], n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape ``(batch, 1, n_wavelengths)``

        Returns
        -------
        Tensor of shape ``(batch, n_outputs)``
        """
        x = self.init_conv(x)
        x = self.res_blocks(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# Autoencoder
# ═══════════════════════════════════════════════════════════════════════════════


def _conv1d_output_size(n: int) -> int:
    """Compute output spatial size after one Conv1D(k=3, s=2, p=1).

    Formula: ``floor((n + 2*p - d*(k-1) - 1) / s) + 1``
    With k=3, s=2, p=1, d=1: ``floor((n + 2 - 2 - 1) / 2) + 1 = ceil(n / 2)``
    """
    return (n + 1) // 2


def _conv_transpose1d_output_size(n: int) -> int:
    """Compute output spatial size after one ConvTranspose1D(k=4, s=2, p=1).

    Formula: ``(n - 1) * s - 2*p + d*(k-1) + o_pad + 1``
    With k=4, s=2, p=1, d=1, o_pad=0: ``2 * n``
    """
    return 2 * n


class _Encoder(nn.Module):
    """Encoder: compresses 1-D spectral input to a low-dimensional latent code.

    Parameters
    ----------
    n_wavelengths : int
    latent_dim : int, default 16
    """

    def __init__(self, n_wavelengths: int, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_wavelengths = n_wavelengths

        # 4 conv layers with stride=2: compute spatial dim after each
        spatial = n_wavelengths
        for _ in range(4):
            spatial = _conv1d_output_size(spatial)
        self._encoder_spatial = spatial  # save for decoder

        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

        self.fc_mu = nn.Linear(128 * spatial, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode to latent code.

        Parameters
        ----------
        x : Tensor ``(batch, 1, n_wavelengths)``

        Returns
        -------
        latent : Tensor ``(batch, latent_dim)``
        """
        h = self.conv_layers(x)
        h = h.view(h.size(0), -1)
        return self.fc_mu(h)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent code (alias for forward)."""
        return self.forward(x)


class _Decoder(nn.Module):
    """Decoder: reconstructs spectral signal from latent code.

    Parameters
    ----------
    latent_dim : int
    encoder_spatial : int
        Spatial dimension of encoder output.
    n_wavelengths : int
        Target output length.
    """

    def __init__(self, latent_dim: int, encoder_spatial: int, n_wavelengths: int):
        super().__init__()
        self.n_wavelengths = n_wavelengths
        self.encoder_spatial = encoder_spatial

        self.fc = nn.Linear(latent_dim, 128 * encoder_spatial)

        self.deconv_layers = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1),
        )

        # Compute decoder output size to handle trim/pad
        dec_spatial = encoder_spatial
        for _ in range(4):
            dec_spatial = _conv_transpose1d_output_size(dec_spatial)
        self._decoder_spatial = dec_spatial

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent code to reconstructed spectrum.

        Parameters
        ----------
        z : Tensor ``(batch, latent_dim)``

        Returns
        -------
        x_recon : Tensor ``(batch, 1, n_wavelengths)``
        """
        h = self.fc(z)
        h = h.view(h.size(0), 128, self.encoder_spatial)
        h = self.deconv_layers(h)
        # Trim or pad to exact n_wavelengths
        if h.size(-1) != self.n_wavelengths:
            if h.size(-1) > self.n_wavelengths:
                h = h[:, :, :self.n_wavelengths]
            else:
                pad = self.n_wavelengths - h.size(-1)
                h = torch.nn.functional.pad(h, (0, pad))
        return h


class Autoencoder(nn.Module):
    """Convolutional Autoencoder for 1-D spectral data.

    Learns a compressed latent representation of the input spectrum and
    reconstructs it.  After training, the encoder can be used as a feature
    extractor for transfer learning.

    Parameters
    ----------
    n_wavelengths : int
    latent_dim : int, default 16
    """

    def __init__(self, n_wavelengths: int, latent_dim: int = 16):
        super().__init__()
        self.n_wavelengths = n_wavelengths
        self.latent_dim = latent_dim
        self.encoder = _Encoder(n_wavelengths, latent_dim)
        self.decoder = _Decoder(latent_dim, self.encoder._encoder_spatial, n_wavelengths)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode then decode.

        Parameters
        ----------
        x : Tensor ``(batch, 1, n_wavelengths)``

        Returns
        -------
        x_recon : Tensor ``(batch, 1, n_wavelengths)``
        """
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input (alias for forward).

        Parameters
        ----------
        x : Tensor ``(batch, 1, n_wavelengths)``

        Returns
        -------
        x_recon : Tensor ``(batch, 1, n_wavelengths)``
        """
        return self.forward(x)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent code.

        Parameters
        ----------
        x : Tensor ``(batch, 1, n_wavelengths)``

        Returns
        -------
        latent : Tensor ``(batch, latent_dim)``
        """
        return self.encoder(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Transfer Learning Model
# ═══════════════════════════════════════════════════════════════════════════════


class TransferModel(nn.Module):
    """Wrapper for transfer learning: pretrained encoder + task-specific head.

    The encoder is frozen initially and only the head is trained.  Optionally,
    the entire model can be unfrozen for fine-tuning all layers.

    Parameters
    ----------
    encoder : nn.Module
        Pretrained encoder (must have an ``encode()`` method).
    latent_dim : int
        Dimensionality of encoder output.
    n_outputs : int, default 1
        Number of output units for the task head.
    freeze_encoder : bool, default True
        If ``True``, only the task head is trained.
    """

    def __init__(
        self,
        encoder: nn.Module,
        latent_dim: int,
        n_outputs: int = 1,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.latent_dim = latent_dim

        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, n_outputs),
        )

        if freeze_encoder:
            self._set_encoder_grad(requires_grad=False)

    def _set_encoder_grad(self, requires_grad: bool) -> None:
        """Freeze or unfreeze encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = requires_grad
        self.freeze_encoder = not requires_grad

    def unfreeze_encoder(self) -> None:
        """Unfreeze the encoder for full fine-tuning."""
        self._set_encoder_grad(requires_grad=True)

    def freeze_encoder_now(self) -> None:
        """Re-freeze encoder (head-only training)."""
        self._set_encoder_grad(requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode → task head.

        Parameters
        ----------
        x : Tensor ``(batch, 1, n_wavelengths)``

        Returns
        -------
        output : Tensor ``(batch, n_outputs)``
        """
        z = self.encoder.encode(x)
        return self.head(z)


# ═══════════════════════════════════════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════════════════════════════════════


def train_model(
    model: nn.Module,
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    epochs: int = 100,
    lr: float = 0.001,
    batch_size: int = 32,
    validation_split: float = 0.2,
    early_stopping: int = 10,
    lr_patience: int = 5,
    lr_factor: float = 0.5,
    task: str = "regression",
    verbose: bool = True,
    device: Optional[torch.device] = None,
    return_best: bool = True,
) -> Dict[str, Any]:
    """Train a PyTorch model with early stopping and learning rate scheduling.

    Parameters
    ----------
    model : nn.Module
        PyTorch model to train.
    X : ndarray of shape ``(n_samples, n_wavelengths)``
        Training spectral data.
    y : ndarray of shape ``(n_samples,)``, optional
        Target values.  If ``None``, the model is trained in
        reconstruction mode (autoencoder) where the target equals the input.
    epochs : int, default 100
        Maximum number of epochs.
    lr : float, default 0.001
        Initial learning rate.
    batch_size : int, default 32
        Batch size for training.
    validation_split : float, default 0.2
        Fraction of data used for validation (0 to 1).
    early_stopping : int, default 10
        Patience for early stopping (epochs without val loss improvement).
    lr_patience : int, default 5
        Patience for LR scheduler (epochs without improvement).
    lr_factor : float, default 0.5
        Factor to multiply LR by on plateau.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    verbose : bool, default True
        Print progress during training.
    device : torch.device, optional
        Device to use.  Defaults to auto-detected.
    return_best : bool, default True
        Return the best model (by val loss) instead of the last one.

    Returns
    -------
    result : dict with keys:
        - ``'history'``: dict with 'train_loss' and 'val_loss' lists
        - ``'best_model'``: state_dict of best model
        - ``'best_epoch'``: epoch index of best model (0-indexed)
        - ``'final_model'``: state_dict of model after last epoch
    """
    if device is None:
        device = DEVICE

    X, y = _validate_spectral_data(X, y)

    # Determine loss function and target tensor
    if y is None:
        # Reconstruction mode (autoencoder): target = input
        X_t = _to_torch_tensor(X, device=device)
        y_t = X_t
        loss_fn = nn.MSELoss()
    elif task == "classification":
        X_t, y_t = _to_torch_tensor(X, y, device=device)
        y_t = y_t.long()
        loss_fn = nn.CrossEntropyLoss()
    else:  # regression
        X_t, y_t = _to_torch_tensor(X, y, device=device)
        loss_fn = nn.MSELoss()

    # Split into train / val
    dataset = TensorDataset(X_t, y_t)
    n_total = len(dataset)
    n_val = max(0, min(n_total - 1, int(n_total * validation_split)))
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(42)

    if n_val > 0 and n_train > 1:
        train_dataset, val_dataset = random_split(
            dataset, [n_train, n_val], generator=generator,
        )
        train_loader = DataLoader(
            train_dataset, batch_size=min(batch_size, n_train), shuffle=True,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=min(batch_size, n_val), shuffle=False,
        )
    else:
        # No validation — use all data for training
        train_loader = DataLoader(
            dataset, batch_size=min(batch_size, n_total), shuffle=True,
        )
        val_loader = None

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience,
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state_dict = copy.deepcopy(model.state_dict())
    best_epoch = 0
    early_stop_counter = 0

    for epoch in range(epochs):
        # ── Training ────────────────────────────────────────────────────────
        model.train()
        train_loss_sum = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)

            if y is None:
                # Reconstruction: pred is (batch, 1, n_wavelengths),
                # target is (batch, 1, n_wavelengths)
                loss = loss_fn(pred, batch_y)
            elif task == "classification":
                pred = pred.squeeze(1) if pred.dim() > 2 else pred
                loss = loss_fn(pred, batch_y)
            else:
                loss = loss_fn(pred.squeeze(), batch_y)

            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * batch_X.size(0)

        avg_train_loss = train_loss_sum / n_train

        # ── Validation ──────────────────────────────────────────────────────
        model.eval()
        val_loss_sum = 0.0
        if val_loader is not None:
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    pred = model(batch_X)

                    if y is None:
                        loss = loss_fn(pred, batch_y)
                    elif task == "classification":
                        pred = pred.squeeze(1) if pred.dim() > 2 else pred
                        loss = loss_fn(pred, batch_y)
                    else:
                        loss = loss_fn(pred.squeeze(), batch_y)

                    val_loss_sum += loss.item() * batch_X.size(0)

            avg_val_loss = val_loss_sum / n_val
        else:
            avg_val_loss = avg_train_loss  # use train loss as proxy

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)

        # LR scheduling
        scheduler.step(avg_val_loss)

        # Checkpoint best model
        if val_loader is not None and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state_dict = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            early_stop_counter = 0
        elif val_loader is None:
            # Always save latest when no validation
            best_state_dict = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        else:
            early_stop_counter += 1

        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(
                f"  Epoch {epoch + 1:3d}/{epochs}  "
                f"train_loss={avg_train_loss:.6f}  "
                f"val_loss={avg_val_loss:.6f}  "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )

        # Early stopping
        if early_stopping is not None and early_stop_counter >= early_stopping:
            if verbose:
                print(f"  Early stopping triggered at epoch {epoch + 1}")
            break

    # Restore best model
    if return_best and best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return {
        "history": history,
        "best_model": best_state_dict,
        "best_epoch": best_epoch,
        "final_model": copy.deepcopy(model.state_dict()),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics computation
# ═══════════════════════════════════════════════════════════════════════════════


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> Dict[str, float]:
    """Compute standard regression or classification metrics.

    Parameters
    ----------
    y_true : ndarray
    y_pred : ndarray
    task : str
        ``"regression"`` or ``"classification"``.

    Returns
    -------
    metrics : dict
    """
    y_true = np.asarray(y_true, dtype=np.float32).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float32).ravel()

    if task == "classification":
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_true.astype(int), y_pred.astype(int))
        return {"accuracy": float(acc)}
    else:
        # Regression metrics
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))
        return {
            "r2": float(r2),
            "mse": float(mse),
            "rmse": float(rmse),
            "mae": float(mae),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Model building
# ═══════════════════════════════════════════════════════════════════════════════


def _get_n_outputs(y: np.ndarray, task: str) -> int:
    """Determine the number of output units from the task and target data."""
    if task == "classification":
        return int(len(np.unique(y)))
    return 1


def _build_and_train_cnn1d(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    **kwargs,
) -> Dict[str, Any]:
    """Build and train a 1-D CNN model."""
    n_wavelengths = X.shape[1]
    n_outputs = _get_n_outputs(y, task)

    model = CNN1D(n_wavelengths=n_wavelengths, n_outputs=n_outputs)

    train_result = train_model(
        model, X, y, task=task, **kwargs,
    )
    model.load_state_dict(train_result["best_model"])

    # Predict on training data for metrics
    X_t = _to_torch_tensor(X, device=DEVICE)
    model.eval()
    with torch.no_grad():
        preds = model(X_t).cpu().numpy().ravel()

    train_metrics = _compute_metrics(y, preds, task)

    # Validation metrics (if validation split was used)
    val_split = kwargs.get("validation_split", 0.2)
    val_metrics = {}
    if val_split > 0 and len(train_result["history"]["val_loss"]) > 0:
        # Reconstruct val data — predict on the full set is approximate;
        # we store the best val_loss from training as a signal
        best_val_loss = min(train_result["history"]["val_loss"])
        val_metrics["best_val_loss"] = float(best_val_loss)

    return {
        "model": _PredictorWrapper(model),
        "history": train_result["history"],
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_epoch": train_result["best_epoch"],
    }


def _build_and_train_resnet(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    **kwargs,
) -> Dict[str, Any]:
    """Build and train a ResNet-1D model."""
    n_wavelengths = X.shape[1]
    n_outputs = _get_n_outputs(y, task)

    model = ResNet1D(n_wavelengths=n_wavelengths, n_outputs=n_outputs)

    train_result = train_model(
        model, X, y, task=task, **kwargs,
    )
    model.load_state_dict(train_result["best_model"])

    X_t = _to_torch_tensor(X, device=DEVICE)
    model.eval()
    with torch.no_grad():
        preds = model(X_t).cpu().numpy().ravel()

    train_metrics = _compute_metrics(y, preds, task)

    # Validation metrics
    val_split = kwargs.get("validation_split", 0.2)
    val_metrics = {}
    if val_split > 0 and len(train_result["history"]["val_loss"]) > 0:
        best_val_loss = min(train_result["history"]["val_loss"])
        val_metrics["best_val_loss"] = float(best_val_loss)

    return {
        "model": _PredictorWrapper(model),
        "history": train_result["history"],
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_epoch": train_result["best_epoch"],
    }


def _build_and_train_autoencoder(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    latent_dim: int = 16,
    **kwargs,
) -> Dict[str, Any]:
    """Build and train an Autoencoder model."""
    # Remove 'task' from kwargs if present (autoencoder is always reconstruction)
    kwargs.pop("task", None)

    n_wavelengths = X.shape[1]

    model = Autoencoder(n_wavelengths=n_wavelengths, latent_dim=latent_dim)

    train_result = train_model(
        model, X, y=None, **kwargs,
    )
    model.load_state_dict(train_result["best_model"])

    # Compute reconstruction error
    X_t = _to_torch_tensor(X, device=DEVICE)
    model.eval()
    with torch.no_grad():
        recon = model(X_t).cpu().numpy()
    X_np = X.astype(np.float32).reshape(recon.shape)
    recon_mse = float(np.mean((X_np - recon) ** 2))

    return {
        "model": _PredictorWrapper(model),
        "history": train_result["history"],
        "reconstruction_mse": recon_mse,
        "encoder": model.encoder,
        "best_epoch": train_result["best_epoch"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════


def build_dl_model(
    X: np.ndarray,
    y: np.ndarray,
    method: str = "cnn1d",
    task: str = "regression",
    **kwargs,
) -> Dict[str, Any]:
    """Build and train a deep learning model for spectral data.

    Parameters
    ----------
    X : ndarray of shape ``(n_samples, n_wavelengths)``
        Training spectral data.
    y : ndarray of shape ``(n_samples,)``
        Target values.  For autoencoder this is ignored.
    method : str, default ``"cnn1d"``
        One of ``"cnn1d"``, ``"resnet"``, ``"autoencoder"``.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    **kwargs
        Additional arguments passed to ``train_model()``:
        ``epochs``, ``lr``, ``batch_size``, ``validation_split``,
        ``early_stopping``, etc.

    Returns
    -------
    result : dict with keys:
        - ``'model'``: the trained PyTorch ``nn.Module``
        - ``'history'``: training history dict
        - ``'train_metrics'``: metrics on training data
        - ``'val_metrics'``: validation metrics (if applicable)
        - ``'best_epoch'``: epoch of best model

    Raises
    ------
    ValueError
        If *method* is not recognised.
    """
    # Sensible default: 20% validation split, best-model selection
    kwargs.setdefault("validation_split", 0.2)

    if method == "autoencoder":
        # Autoencoder: validate X only (self-supervised; y is ignored)
        X, _ = _validate_spectral_data(X)
        return _build_and_train_autoencoder(X, y=None, **kwargs)

    X, y = _validate_spectral_data(X, y)

    if method == "cnn1d":
        return _build_and_train_cnn1d(X, y, task=task, **kwargs)
    elif method == "resnet":
        return _build_and_train_resnet(X, y, task=task, **kwargs)
    else:
        raise ValueError(
            f"Unknown DL method: {method!r}. "
            f"Available: {', '.join(get_dl_options().keys())}"
        )


def pretrain_encoder(
    X: np.ndarray,
    method: str = "autoencoder",
    latent_dim: int = 16,
    epochs: int = 50,
    **kwargs,
) -> nn.Module:
    """Pretrain an encoder using self-supervised learning (autoencoding).

    Parameters
    ----------
    X : ndarray of shape ``(n_samples, n_wavelengths)``
        Unlabeled spectral data for pretraining.
    method : str, default ``"autoencoder"``
        Pretraining method (currently only ``"autoencoder"``).
    latent_dim : int, default 16
        Dimensionality of the latent code.
    epochs : int, default 50
        Number of training epochs.
    **kwargs
        Additional arguments passed to ``train_model()``.

    Returns
    -------
    encoder : nn.Module
        Pretrained encoder with ``.encode(x)`` method.

    Raises
    ------
    ValueError
        If *method* is not supported.
    """
    X, _ = _validate_spectral_data(X)

    if method != "autoencoder":
        raise ValueError(
            f"Unknown pretraining method: {method!r}. "
            f"Currently only 'autoencoder' is supported."
        )

    n_wavelengths = X.shape[1]
    autoenc = Autoencoder(n_wavelengths=n_wavelengths, latent_dim=latent_dim)

    train_result = train_model(
        autoenc, X, y=None, epochs=epochs, **kwargs,
    )
    autoenc.load_state_dict(train_result["best_model"])

    return _PredictorWrapper(autoenc.encoder)


def finetune_model(
    encoder: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    task: str = "regression",
    epochs: int = 50,
    freeze_encoder: bool = True,
    **kwargs,
) -> TransferModel:
    """Finetune a pretrained encoder for a specific task.

    Replaces the decoder/head with a task-specific prediction head and
    trains on labeled data.  By default, only the head is trained while
    the encoder is frozen.

    Parameters
    ----------
    encoder : nn.Module
        Pretrained encoder with ``.encode(x)`` returning ``(batch, latent_dim)``.
    X : ndarray of shape ``(n_samples, n_wavelengths)``
        Labeled spectral data.
    y : ndarray of shape ``(n_samples,)``
        Target values.
    task : str, default ``"regression"``
        ``"regression"`` or ``"classification"``.
    epochs : int, default 50
        Number of finetuning epochs.
    freeze_encoder : bool, default True
        If ``True``, only the task head is trained (encoder frozen).
    **kwargs
        Additional arguments passed to ``train_model()``.

    Returns
    -------
    model : TransferModel
        Finetuned model with ``.predict()`` method (see ``transfer_predict``).
    """
    X, y = _validate_spectral_data(X, y)
    n_outputs = _get_n_outputs(y, task)

    # Infer latent_dim from encoder
    with torch.no_grad():
        X_t = _to_torch_tensor(X[:2], device=next(encoder.parameters()).device)
        latent_dim = encoder.encode(X_t).size(-1)

    transfer = TransferModel(
        encoder=encoder,
        latent_dim=latent_dim,
        n_outputs=n_outputs,
        freeze_encoder=freeze_encoder,
    )

    train_result = train_model(
        transfer, X, y, epochs=epochs, task=task, **kwargs,
    )
    transfer.load_state_dict(train_result["best_model"])

    return _PredictorWrapper(transfer)


def transfer_predict(
    model: TransferModel,
    X_new: np.ndarray,
) -> np.ndarray:
    """Predict using a transfer-learned model.

    Parameters
    ----------
    model : TransferModel
        Finetuned transfer model.
    X_new : ndarray of shape ``(n_samples, n_wavelengths)``
        New spectral data.

    Returns
    -------
    y_pred : ndarray of shape ``(n_samples,)``
        Predicted values.
    """
    X_new, _ = _validate_spectral_data(X_new)
    device = next(model.parameters()).device
    X_t = _to_torch_tensor(X_new, device=device)

    model.eval()
    with torch.no_grad():
        preds = model(X_t).cpu().numpy().ravel()
    return preds


def get_dl_options() -> Dict[str, Dict[str, Any]]:
    """Return descriptions of all available deep learning methods.

    Returns
    -------
    options : dict
        Mapping from method key to description, model class, and usage hint.
    """
    return {
        "cnn1d": {
            "description": (
                "1-D Convolutional Neural Network. "
                "3 conv layers with pooling + FC head. "
                "Best for: spectral regression and classification with "
                "local feature learning."
            ),
            "model_class": CNN1D,
            "supports": ["regression", "classification"],
            "example": (
                'result = build_dl_model(X, y, method="cnn1d", task="regression")\n'
                'model = result["model"]\n'
                'preds = model(torch.tensor(X_new).unsqueeze(1)).numpy()'
            ),
        },
        "resnet": {
            "description": (
                "ResNet-1D with 4 residual blocks (16→32→64→128 channels). "
                "Skip connections enable training deeper networks. "
                "Best for: complex spectral patterns where deeper architectures help."
            ),
            "model_class": ResNet1D,
            "supports": ["regression", "classification"],
            "example": (
                'result = build_dl_model(X, y, method="resnet", task="regression")\n'
                'model = result["model"]'
            ),
        },
        "autoencoder": {
            "description": (
                "Convolutional Autoencoder for unsupervised feature learning. "
                "Encoder-decoder with bottleneck. "
                "Best for: dimensionality reduction, anomaly detection, "
                "and pretraining for transfer learning."
            ),
            "model_class": Autoencoder,
            "supports": ["reconstruction"],
            "example": (
                'result = build_dl_model(X, y, method="autoencoder")\n'
                'encoder = result["encoder"]\n'
                'recon_mse = result["reconstruction_mse"]'
            ),
        },
    }


def get_available_methods() -> List[str]:
    """Return list of available DL method names.

    Returns
    -------
    methods : list of str
    """
    return sorted(get_dl_options().keys())
