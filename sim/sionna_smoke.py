"""Sionna RT smoke test: one WiFi link in a closed box room -> 256-subcarrier CSI (80 MHz, Nexmon-like).
Runs on CPU (Mitsuba LLVM backend), ~1 s.  pip install sionna-rt
"""
import time, numpy as np, mitsuba as mi
import sionna.rt as rt
from sionna.rt import load_scene, Transmitter, Receiver, PlanarArray, PathSolver, subcarrier_frequencies
t0=time.time()
scene = load_scene(rt.scene.box)                    # built-in closed box (a "room")
scene.frequency = 5.21e9                             # WiFi ch 42 centre (80 MHz)
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.add(Transmitter("ap", position=[-1.5, 0.0, 1.0]))
scene.add(Receiver("pi", position=[1.5, 0.5, 1.0]))
paths = PathSolver()(scene, max_depth=3, los=True, specular_reflection=True)
f = subcarrier_frequencies(256, 312.5e3)            # 80 MHz, 256 subcarriers like Nexmon
h = paths.cfr(frequencies=f, normalize=False, out_type="numpy")
print('cfr shape', h.shape, 'paths', paths.a[0].shape if isinstance(paths.a, tuple) else None, f'{time.time()-t0:.1f}s')
print('|H| dB range', np.round(20*np.log10(np.abs(h).squeeze()+1e-12).min(),1), np.round(20*np.log10(np.abs(h).squeeze()+1e-12).max(),1))
print('objects', list(scene.objects.keys())[:10])
