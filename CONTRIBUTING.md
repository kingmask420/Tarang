# Contributing to Tarang

Tarang aims to be the place where radio sensing research is reproducible: every number in
[BENCHMARKS.md](BENCHMARKS.md) comes with the command that produced it.

You can help without any hardware. The simulator, MM-Fi replay and all tests run on a laptop.

## Set up (5 minutes)

```bash
git clone https://github.com/kingmask420/Tarang && cd Tarang
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[all]"
python -m pytest -q                                      # ~3 min, all green before you start
tarang serve --config configs/demo_sim.yaml             # http://127.0.0.1:8000
```

## Ways to contribute

| You have... | Good places to start |
|---|---|
| Only a laptop | improve a model (see `tarang/ml/`), add a test, fix docs, take an issue labelled `good first issue` |
| A Raspberry Pi 3B+/4/5 | record Nexmon CSI in your room and share it (with consent) for the dataset; check the Pi 5 setup steps |
| An RTL-SDR | capture an LTE cell near you (`rtl_sdr -f <Hz> -s 1920000 -n 19200000 cell.cu8`), run `tarang lte-scan cell.cu8`, report what worked in an issue |
| An ESP32 / Intel AX210 / TI radar / UWB | write or test a source plugin |
| ML / signal-processing skills | the open research problems in [ROADMAP.md](ROADMAP.md) |

## Adding a source (new hardware)

1. Create `tarang/sources/<name>.py` with a class that subclasses `Source` and implements
   `async def frames(self)`, yielding `CsiFrame`, `RadarFrame`, `CellularFrame` or `PoseFrame`
   (see `tarang/types.py`).
2. Set `provenance` correctly: `"live"` for hardware, `"replay"` for files, `"simulated"` for
   synthetic data. The dashboard shows it, and it must never be wrong.
3. Register it in `tarang/sources/registry.py`.
4. Add a round-trip test: build the binary format in the test, parse it, and compare. See
   `tests/test_parsers.py`.

## Adding a model

Models live in `tarang/ml/models.py` and train through `tarang train`. A new model must:

- take `(B, packets, rx, subcarriers)` amplitudes, standardised as in `ml/data.py`, and return
  `(B, 17, 3)`. Generative models also provide `sample(x, k)` returning `(B, k, 17, 3)`;
- report results with `tarang train` on the protocols in BENCHMARKS.md. A model that cannot beat
  the mean-pose baseline on the cross-subject or cross-environment split has learned nothing that
  transfers, and we say so.

## Rules that keep the project trustworthy

- **No result without its command.** A pull request that changes a number in BENCHMARKS.md
  includes the exact command and the config it used.
- **No leakage.** Splits are by whole sequence, subject or environment, never by frame.
- **Never relabel provenance.** Simulated data stays "simulated" through recording and replay.
- **Receive-only on licensed bands.** No code that transmits on cellular frequencies or decodes
  user traffic will be accepted.
- **Consent for human data.** Recordings of people need their consent and must not contain faces
  or names.

## Style

Python ≥ 3.10, type hints, docstrings that say *why*. Keep modules small. If a function needs a
paragraph of explanation, put the physics or the reference in its docstring.
