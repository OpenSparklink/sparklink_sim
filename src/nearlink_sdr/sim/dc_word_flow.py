"""Cycle model of the signed DC stage. A source gap remains observable by tag."""

from collections import deque
from dataclasses import dataclass

__all__ = ["DCWordFlow"]


@dataclass(frozen=True)
class DCWordFlow:
    """Parallel I/Q, three registered arithmetic stages, one feedback owner.

    Allow one cycle each for the rounded estimate, subtract and accumulator
    write. Reserve an output slot at issue. Every ADC arrival is counted,
    including arrivals dropped on overflow. Costs describe the DC boundary.
    """

    clock_hz: int = 200_000_000
    input_hz: int = 16_000_000
    depth: int = 2
    stable: bool = False

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.clock_hz, self.input_hz, self.depth))
                or not 0 < self.input_hz <= self.clock_hz or not 1 <= self.depth <= 8
                or type(self.stable) is not bool):
            raise ValueError("Need a bounded DC calendar and positive rates")

    def estimate(self, shift=7):
        """Charge two finite queues, tags, intermediate words and feedback state."""
        if type(shift) is not int or not 4 <= shift <= 10:
            raise ValueError("Need a supported shift")
        adc, residual, tag = 24, 26, 63
        fifo_bits = self.depth*(adc+tag+residual+tag)
        # Both banks' head/tail/occupancy, feedback phase, valid, source tag,
        # raw input, rounded mean, and residual while the service owns them.
        fifo_control_bits = 4*(self.depth-1).bit_length()+2*self.depth.bit_length()
        intermediate_bits = adc + adc + residual + tag + 3
        estimate_bits = 2*(12+shift)
        if self.stable:
            # I/Q block sums and prior sums, bias, unsigned power, AC floor,
            # phase/release/valid, and wide registered comparator operands.
            estimate_bits = 36 + 36 + 24 + 30 + 24 + 12 + 2*40+36
        return dict(
            arithmetic_per_sample={"adds": 4, "subtracts": 2,
                                   "constant_shifts": 0 if self.stable else 2,
                                   "multipliers": 2 if self.stable else 0},
            boundary_ops_upper=(dict(squares=2, adds=6, subtracts=4, absolute_values=4,
                                     compares=10, constant_shifts=7) if self.stable else {}),
            boundary_squares=2 if self.stable else 0,
            square_lanes_reused=2 if self.stable else 0,
            estimate_bits=estimate_bits, fifo_bits=fifo_bits,
            fifo_control_bits=fifo_control_bits, registers_bits=intermediate_bits,
            modeled_storage_bits=(estimate_bits+fifo_bits+fifo_control_bits+intermediate_bits),
            fifo_ports_per_direction="one read and one write per edge",
            ii_cycles=3, pipeline_cycles=3,
            boundary_pipeline_cycles=11 if self.stable else 3,
            adc_bits=12, residual_bits=13,
            modeled_modules=("DC pipeline", "input FIFO", "output FIFO"),
            physical_mapping_verified=False,
        )

    def simulate(self, count, *, stalls=(), sink=None, drop_sink=None):
        """Observe finite credit, ready/valid timing, and every lost source tag."""
        if type(count) is not int or not 0 <= count < 1 << 62:
            raise ValueError("Need a finite ADC sample count")
        if any(type(a) is not int or type(b) is not int or a < 0 or b <= a
               for a, b in stalls):
            raise ValueError("Stalls are nonempty bounded half-open edge ranges")
        ready = deque(sorted(stalls))
        incoming, outgoing = deque(), deque()
        pending = None
        cycle = index = retired = lost = peak_in = peak_out = delay = issued = 0
        while index < count or incoming or outgoing or pending:
            while ready and cycle >= ready[0][1]:
                ready.popleft()
            blocked = bool(ready and cycle >= ready[0][0])
            if pending and pending[2] <= cycle:
                outgoing.append(pending[:2])
                pending = None
                peak_out = max(peak_out, len(outgoing))
            if outgoing and not blocked:
                tag, captured = outgoing.popleft()
                delay = max(delay, cycle-captured)
                retired += 1
                if sink is not None:
                    sink(tag, cycle)
            if (pending is None and incoming and len(outgoing) < self.depth):
                tag, captured = incoming.popleft()
                issued += 1
                boundary = self.stable and issued % 64 == 0
                pending = tag, captured, cycle+(11 if boundary else 3)
            if index < count and cycle*self.input_hz >= index*self.clock_hz:
                if len(incoming) == self.depth:
                    lost += 1
                    if drop_sink is not None:
                        drop_sink(index, cycle)
                else:
                    incoming.append((index, cycle))
                    peak_in = max(peak_in, len(incoming))
                index += 1
            cycle += 1
        if retired+lost != count:
            raise RuntimeError("DC calendar lost ownership accounting")
        return dict(arrivals=count, consumed=retired, dropped=lost,
                    peak_input=peak_in, peak_output=peak_out, max_edges=delay,
                    edges=cycle, adc_backpressure=False, output_depth=self.depth)
