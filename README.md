# Berger-Zhang-Project

Numerical verification for *On the Tightness of the Zhang–Berger Region for Two-Description Coding* by Chris Brolin, Jun Chen, and Yi Liu.

## Reproduce the calculations

Download or clone this repository and run the following commands from its root with Python 3. Use the default Python mode so that assertions are enabled.

```sh
python3 -m pip install numpy scipy mpmath
python3 verify_global.py
python3 verify_witness.py
```

- `verify_global.py` reads `global_certificate.json` and checks the global single-letter bound in (213). The stored certificate has 7,037 boxes, including 5,943 with a constant vector and 1,094 with an affine vector.
- `verify_witness.py` checks the ternary two-letter construction and the six-symbol example. The certified ternary sum-rate gap in (220) exceeds 1.22709 × 10⁻⁶ nats per source symbol. The six-symbol construction at t = 5/12 gives approximately 3.055807719256 bits per source symbol, as reported in (149).

These commands were tested with Python 3.12.2, NumPy 1.26.4, SciPy 1.13.1, and mpmath 1.3.0.
