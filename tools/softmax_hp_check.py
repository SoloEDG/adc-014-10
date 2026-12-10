#!/usr/bin/env python3
"""Independent two-pass softmax reference in 80-digit decimal precision.

The C++ production path and its f64 reference are both driven over stdin in
hex-float form and checked position by position against this implementation,
which shares no code with the C++ project. Run with:

    python3 -I tools/softmax_hp_check.py build/softmax_driver
"""
import struct
import subprocess
import sys
from decimal import Decimal, getcontext

PREC = 80
getcontext().prec = PREC


def f32(x):
    """Round a Python float to the nearest binary32 value."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_step(x, up):
    """Next binary32 value above (up=True) or below x."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    bits += 1 if up else -1
    return struct.unpack("<f", struct.pack("<I", bits))[0]


FLT_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


def hp_softmax(values):
    """Two-pass reference: max pass, then exp/sum, all in high precision."""
    if not values:
        return []
    dec = [Decimal(v) for v in values]  # exact representation of each f32
    m = max(dec)
    total = sum((d - m).exp() for d in dec)
    return [(d - m).exp() / total for d in dec]


def run_driver(driver, mode, values):
    tokens = [str(len(values))] + [float(v).hex() for v in values]
    proc = subprocess.run(
        [driver, mode], input=" ".join(tokens), text=True,
        capture_output=True, check=False,
    )
    lines = proc.stdout.split()
    if lines and lines[0] == "ERROR":
        return None, proc.returncode
    if proc.returncode != 0:
        raise RuntimeError(f"driver failed: {proc.stderr}")
    return [float.fromhex(tok) for tok in lines], proc.returncode


def check_case(name, values):
    ref = hp_softmax(values)
    for mode in ("prod", "ref"):
        got, rc = run_driver(sys.argv[1], mode, values)
        if got is None:
            raise AssertionError(f"{name} [{mode}]: unexpected rejection rc={rc}")
        if len(got) != len(values):
            raise AssertionError(f"{name} [{mode}]: length {len(got)} != {len(values)}")
        for i, (g, r) in enumerate(zip(got, ref)):
            r_f = float(r)  # f64 is the deliverable precision; HP value is the truth
            tol = 1e-12 + 1e-12 * abs(r_f)
            if abs(g - r_f) > tol:
                raise AssertionError(
                    f"{name} [{mode}] index {i}: {g!r} vs hp {r_f!r}")
        if values:
            total = sum(got)
            if abs(total - 1.0) > 1e-12:
                raise AssertionError(f"{name} [{mode}]: outputs sum to {total}")
    print(f"ok  {name:32s} n={len(values)}")


def check_rejected(name, values):
    for mode in ("prod", "ref"):
        got, rc = run_driver(sys.argv[1], mode, values)
        # The f64 reference has no finite guard; only prod must fail loudly.
        if mode == "prod" and (got is not None or rc == 0):
            raise AssertionError(f"{name}: non-finite input was not rejected")
    print(f"ok  {name:32s} rejected as required")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I softmax_hp_check.py <driver-binary>")

    # 1. Empty input -> empty output.
    check_case("empty", [])

    # 2. Strongly negative values: naive exp() underflows in any float,
    #    the stable path must still recover the full distribution.
    check_case("strong_negative",
               [f32(x) for x in (-1000.0, -1001.5, -1003.25, -1000.0,
                                 -1010.0, -1050.0)])

    # 3. Nearly equal largest finite values: direct exp overflows to inf.
    near_max = [FLT_MAX, f32_step(FLT_MAX, False),
                f32_step(f32_step(FLT_MAX, False), False), FLT_MAX]
    check_case("near_equal_flt_max", near_max)

    # 4. Nearly equal large (but finite) values, adjacent f32 lanes.
    big = f32(1.0e20)
    check_case("near_equal_large",
               [big, f32_step(big, True), big, f32_step(big, False)])

    # 5. Nearly equal values near 1.0, differences at the f32 ulp level.
    one = f32(1.0)
    check_case("near_equal_unit",
               [one, f32_step(one, True), one, f32_step(one, False), one])

    # 6. Ordinary mixed distribution, both signs.
    check_case("mixed", [f32(x) for x in (-5, -1, 0, 0.5, 1, 3, -10, 2.25)])

    # 7. Chunk boundary (chunk size 1024): full chunks plus a short guard
    #    tail whose values are strongly negative.
    boundary = [f32((i % 17) - 8) for i in range(1024)]
    boundary += [f32(-800.0), f32(-801.25), f32(-802.5)]
    check_case("chunk_boundary_tail", boundary)

    # 8. Boundary one element short and one element over a chunk.
    check_case("chunk_minus_one", [f32((i % 13) - 6) for i in range(1023)])
    check_case("chunk_plus_one", [f32((i % 11) - 5) for i in range(1025)])

    # 9. All-equal inputs: every weight must be exactly 1/n.
    check_case("all_equal", [f32(3.5)] * 64)

    # 9b. Multi-chunk ramp: every block has a new, monotonically rising
    #     maximum, forcing the rescale-on-merge branch repeatedly. Mass must
    #     survive every tail merge and the outputs must still sum to one.
    ramp = []
    for block in range(5):
        base = -40.0 + block * 20.0  # block maxima: -40,-20,0,20,40
        ramp += [f32(base + (i % 9) - 4) for i in range(1024)]
    check_case("multi_chunk_rising_max", ramp)

    # 9c. The mirror shape: monotonically falling maxima, so every later
    #     block is the low side of the merge (its sum gets rescaled down).
    falling = []
    for block in range(5):
        base = 40.0 - block * 20.0
        falling += [f32(base + (i % 9) - 4) for i in range(1024)]
    check_case("multi_chunk_falling_max", falling)

    # 10. Non-finite inputs: explicit, indexed failure boundary.
    check_rejected("plus_inf", [1.0, float("inf"), 2.0])
    check_rejected("minus_inf", [1.0, float("-inf"), 2.0])
    check_rejected("nan", [1.0, float("nan"), 2.0])
    check_rejected("nonfinite_in_tail",
                   [f32(x) for x in range(1024)] + [float("inf")])

    print("all high-precision cross-checks passed")


if __name__ == "__main__":
    main()
