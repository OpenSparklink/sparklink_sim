"""Block-stable causal DC offset capture and release before PSK acquisition."""

import numpy as np

from nearlink_sdr.phy.dc_blocker import CausalDCBlocker

__all__ = ["StableDCBlocker"]

_WINDOW = 64


class StableDCBlocker(CausalDCBlocker):
    """Recognize a stable bias on two disjoint blocks, then latch it.

    Cross-multiplied squared coherence, mean magnitude and between-window
    agreement qualify a bias without successive signal-dependent updates.
    Two low-raw-energy blocks release it. All thresholds are stated in input
    IQ units (ADC-code units in the fixed datapath). No packet/CRC feedback.
    """

    _mode = "stable"

    def __init__(self, config, noise_power):
        super().__init__(config)
        if not np.isfinite(noise_power) or not 0 <= noise_power <= 2**40:
            raise ValueError("Need finite AC calibration power")
        self.noise_power = (max(1, round(min(noise_power,2.)*2048**2))
                            if config.fixed else max(0., noise_power))
        self.sum_i = self.sum_q = self.energy = self.count = 0
        self.bias = self.prime = None
        self.quiet_blocks = self.activations = self.active_samples = self.releases = 0

    def _float(self, x):
        return self._accumulate(x.real, x.imag, 1)

    def _fixed(self, x):
        raw=x.view(np.float64).reshape((-1,2))
        quant=np.rint(raw*2048)
        self.clipped_components += int(np.count_nonzero((quant < -2048) | (quant > 2047)))
        codes=np.clip(quant,-2048,2047).astype(np.int64)
        return self._accumulate(codes[:,0],codes[:,1],2048)

    def _accumulate(self, i, q, scale):
        out=np.empty(len(i), complex)
        for k, (x,y) in enumerate(zip(i,q,strict=True)):
            if self.config.fixed:
                x,y=int(x),int(y)
            if self.bias is None:
                out[k]=complex(x,y)/scale
            else:
                a,b=self.bias
                out[k]=complex(x-a,y-b)/scale
                self.active_samples += 1
            self.sum_i += x
            self.sum_q += y
            self.energy += x*x+y*y
            self.count += 1
            if self.count == _WINDOW:
                self._complete_window()
        return out

    def _complete_window(self):
        if self.bias is not None:
            if self.energy <= 4*_WINDOW*self.noise_power:
                self.quiet_blocks += 1
                if self.quiet_blocks == 2:
                    self.bias = self.prime = None
                    self.quiet_blocks = 0
                    self.releases += 1
            else:
                self.quiet_blocks = 0
        else:
            self._observe_candidate()
        self.sum_i = self.sum_q = self.energy = self.count = 0

    def _observe_candidate(self):
        nr = self.sum_i*self.sum_i + self.sum_q*self.sum_q
        qualified=(self.energy>0 and 16*nr >= 15*_WINDOW*self.energy
                   and nr>9*_WINDOW*_WINDOW*self.noise_power)
        if not qualified:
            self.prime = None
            return
        a,b=self.sum_i,self.sum_q
        prev = self.prime
        if prev is not None:
            u,v=prev
            if 4*max(abs(a-u),abs(b-v)) <= max(abs(u),abs(v)):
                # Mitigate ADC noise with two confirmed sums. The first output
                # using this bias is the sample *after* the second window.
                if self.config.fixed:
                    self.bias = (a+u+64)>>7, (b+v+64)>>7
                else:
                    self.bias = (a+u)/128, (b+v)/128
                self.activations += 1
                self.prime = None
                return
        self.prime = (a,b)
