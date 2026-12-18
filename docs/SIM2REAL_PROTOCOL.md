# Real-capture protocol (sim-to-real, step 3)

This is how to record a labelled WiFi CSI capture that Tarang can compare against the room's
Sionna twin. You need about one hour.

**Hardware:** the Airtel Xstream Fiber router (5 GHz WiFi as the transmitter; no internet plan
needed), Raspberry Pi 3B+ and Pi 5 running nexmon_csi (see [HARDWARE.md](HARDWARE.md)), the
laptop, a measuring tape, masking tape, two Ethernet cables.

**Tools:** `sim/real_capture.py` records the capture and labels, then evaluates it.

## 1. Set up the network

```
            Airtel router (AP, 5 GHz, fixed channel 36, 80 MHz)
              |  LAN (Ethernet)        )))  WiFi
            Pi 3B+   Pi 5            laptop (joins the router's 5 GHz WiFi)
         (CSI capture in monitor mode on wlan0, data over Ethernet)
```

1. In the router's settings, set the 5 GHz band to a **fixed channel 36, 80 MHz** (not auto).
   Note the router's 5 GHz MAC address (printed on the label or shown in its WiFi settings).
2. Connect both Pis to the router's LAN ports with Ethernet. Their WiFi chips are used only for
   capturing.
3. Connect the laptop to the router's **5 GHz** WiFi. Note its IP address (`ipconfig`).
4. On each Pi, configure nexmon_csi for channel 36/80, filtered to the router's MAC:
   `makecsiparams -c 36/80 -C 1 -N 1 -m <router-mac>`, then start the agent:
   `sudo python3 tools/pi/nexmon_agent.py --server <laptop-ip> --node pi3b` (`--node pi5` on the
   other Pi).
5. **Traffic:** the router only sends CSI-producing frames when it transmits. On the Pi 3B+
   (over Ethernet) run `sudo ping -i 0.01 <laptop-ip>`. The laptop's replies are irrelevant: the
   router forwards the pings to the laptop over WiFi about 100 times per second, and both Pis
   capture those frames.

## 2. Measure the room (write setup.json)

Choose a corner as the origin. x runs along the longer wall and y along the other wall, in
metres. z is height above the floor.

- Room size `[L, W, H]`, and the wall, floor and ceiling materials. Use the nearest of: concrete,
  brick, plasterboard, wood, glass, marble, chipboard, plywood, metal.
- Large furniture as boxes: centre `[x, y, z]`, half-sizes `[hx, hy, hz]`, material.
- Router antenna position `[x, y, z]`, and each Pi's position (the Pi board, where its antenna
  is).
- 12–20 **spots** on a 1 m grid, at least 0.4 m from walls and furniture. Mark each on the floor
  with tape and write its `[x, y]`.

```json
{"room": {"size": [5.2, 4.1, 2.9], "walls": "brick", "floor": "marble", "ceiling": "plasterboard",
          "furniture": [{"centre": [4.4, 0.6, 0.4], "half": [0.7, 0.4, 0.4], "material": "wood"}]},
 "channel": 42, "bandwidth_mhz": 80,
 "tx": {"name": "airtel-ont", "position": [0.3, 0.2, 1.6], "mac": "aa:bb:cc:dd:ee:ff"},
 "rx": [{"node": "pi3b", "position": [4.9, 3.8, 1.0]}, {"node": "pi5", "position": [4.9, 0.3, 1.1]}],
 "spots": [[1, 1], [2, 1], [3, 1], [1, 2], [2, 2], [3, 2], [1, 3], [2, 3], [3, 3]],
 "empty_seconds": 60, "spot_seconds": 15}
```

(Channel 36 at 80 MHz uses the 80 MHz block centred on channel 42, which is why the file says
`"channel": 42`.)

## 3. Record

```
python sim/real_capture.py record --session sessions/room1 --setup setup.json
```

It waits until both Pis are streaming, then guides you:

1. **Empty room, 60 s.** Everyone leaves (people in the next room are fine, but they should stay
   still).
2. **Each spot, 15 s.** Stand still on the tape, arms relaxed, facing any direction. Press Enter
   when you are in place.

Keep the Pis, the router and the furniture where they were measured. Moving a device by 10 cm
changes its channel.

## 4. Evaluate

```
python sim/real_capture.py evaluate --session sessions/room1 --model sim/out/step5/links_2/bp_cnn.pt
```

This writes `sessions/room1/report.json`, comparing the real capture with its simulated twin
(the same room built from setup.json):

| Metric | What it tells us |
|---|---|
| `backproject` / `bp_cnn` errors, real vs twin | the **sim-to-real gap** in localisation |
| `presence_auc` | whether a person is detectable at all in the real room |
| `change_stat_median_*` | whether a person changes the real channel as much as the sim predicts |
| `empty_room_delay_profile_corr_real_vs_twin` | whether the twin's multipath matches the real room |

Run `python sim/real_capture.py demo --session /tmp/demo` to test the whole chain without
hardware. It builds a session from the simulator in the same format.

## Privacy

A capture records how *you* change a radio channel. Only record people who agreed, and don't
publish captures from homes without the residents' consent.
