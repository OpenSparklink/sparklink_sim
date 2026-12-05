"""Bounded causal complex DC estimator ahead of the PSK energy and FIR paths."""

from dataclasses import dataclass

import numpy as np

__all__ = ["CausalDCBlocker", "DCBlockerConfig"]

_ADC_BITS = 12
_ADC_SCALE = 1 << (_ADC_BITS - 1)


@dataclass(frozen=True)
class DCBlockerConfig:
    """Dyadic update and optional normalized signed-12-bit ADC port."""

    shift: int = 8
    fixed: bool = False
    mode: str = "iir"

    def __post_init__(self):
        if type(self.shift) is not int or not 4 <= self.shift <= 10 or type(self.fixed) is not bool:
            raise ValueError("DC blocker requires shift4..10 and explicit fixed boolean")
        if self.mode not in ("iir", "stable"):
            raise ValueError("Need continuous IIR or stable DC latch")


class CausalDCBlocker:
    """Emit x - mean using only preceding samples, then update mean.

    Instantiation resets I/Q estimates to zero. Fixed input is quantized from
    normalized full scale to signed Q1.11 using nearest/even and saturation.
    The estimate uses two signed (12+shift)-bit states in fractional ADC codes.
    Its rounded integer view uses ties toward positive infinity. Residuals fit
    signed 13-bit codes and are returned in normalized units to the software RX.
    """

    _mode = "iir"

    def __init__(self, config: DCBlockerConfig):
        if not isinstance(config, DCBlockerConfig) or config.mode != self._mode:
            raise ValueError("DCBlockerConfig mode does not match this estimator")
        self.config = config
        self.samples = self.clipped_components = 0
        self.mean = 0j
        self.state_i = self.state_q = 0

    def advance(self, samples):
        """Consume one bounded one-dimensional block."""
        x = np.asarray(samples, dtype=np.complex128)
        if (x.ndim != 1 or len(x) > 4096 or not np.isfinite(x).all()
                or np.any(np.abs(x.real) > 2**40) or np.any(np.abs(x.imag) > 2**40)):
            raise ValueError("Need bounded finite complex samples in a block of up to 4096")
        if self.samples+len(x) >= (1 << 62):
            raise OverflowError("DC blocker sample counter exhausted")
        y = self._fixed(x) if self.config.fixed else self._float(x)
        self.samples += len(x)
        return y

    def _float(self, x):
        alpha = 2.**(-self.config.shift)
        mean = self.mean
        y = np.empty_like(x)
        for i, sample in enumerate(x):
            delta = sample-mean
            y[i] = delta
            mean += alpha*delta
        self.mean = mean
        return y

    def _fixed(self, x):
        cutoff = _ADC_SCALE
        raw_i = np.rint(x.real*cutoff)
        raw_q = np.rint(x.imag*cutoff)
        self.clipped_components += int(
            np.count_nonzero((raw_i < -cutoff) | (raw_i >= cutoff))
            + np.count_nonzero((raw_q < -cutoff) | (raw_q >= cutoff))
        )
        iq = np.clip(raw_i, -cutoff, cutoff-1).astype(np.int64)
        qq = np.clip(raw_q, -cutoff, cutoff-1).astype(np.int64)
        shift = self.config.shift
        half = 1 << (shift-1)
        si, sq = self.state_i, self.state_q
        y = np.empty_like(x)
        for i, (a, b) in enumerate(zip(iq, qq, strict=True)):
            di = int(a)-((si+half) >> shift)
            dq = int(b)-((sq+half) >> shift)
            si += di
            sq += dq
            y[i] = complex(di, dq)/cutoff
        self.state_i, self.state_q = si, sq
        return y
