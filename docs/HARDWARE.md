# Hardware setup

## What each device does

| Device | Role in Tarang |
|---|---|
| Raspberry Pi 3B+ | WiFi CSI receiver (Nexmon, BCM43455c0, 1 antenna, up to 80 MHz / 256 subcarriers) |
| Raspberry Pi 5 | second CSI receiver (Nexmon lists the chip; steps on recent kernels are less proven) or the server |
| Router you own | the transmitter both Pis listen to |
| iPhone X | traffic source (ping the router), and phone video for pose labels |
| Galaxy S23 | alternative traffic source; ARCore poses; cell-info apps to find your serving tower and band |
| Laptop | runs `tarang serve` and trains models |
| TI IWR6843AOPEVM (~$200, optional) | radar for positions and walls; USB to the laptop |
| RTL-SDR (optional) | passive cellular power and Doppler, receive only |

## 1. Pis: Nexmon CSI

**Connect each Pi to your network with Ethernet.** Capturing CSI puts the Pi's WiFi into a
sniffing mode, which takes it off the WiFi network, so the agent can only reach the laptop over
the wired port. On the Windows laptop, allow inbound UDP 5500 in Windows Defender Firewall. When
Python first listens, Windows asks for this; answer "Allow" for private networks.

1. Install nexmon_csi from https://github.com/seemoo-lab/nexmon_csi. Its chip table lists the
   Pi 3B+, 4B and 5. Recent kernels no longer need the patched driver; older ones (4.19, 5.4,
   5.10) do.
2. Find the router's 5 GHz channel and MAC address (router admin page, or `iw dev wlan0 scan` on
   another machine). Use an 80 MHz channel, e.g. 36/80 or 149/80.
3. Copy `tools/pi/` to each Pi and run:
   ```bash
   sudo ./setup_nexmon_csi.sh 36/80 <router MAC> <laptop IP> pi3b      # on the Pi 3B+
   sudo ./setup_nexmon_csi.sh 36/80 <router MAC> <laptop IP> pi5       # on the Pi 5
   ```
   The script stops `wpa_supplicant`, because it hops channels. It then sets the CSI filter,
   checks that packets arrive, and starts `nexmon_agent.py`, which forwards CSI to the laptop
   over UDP port 5500.
4. Generate steady traffic from the router. CSI is only captured when the router transmits.
   Ping something through it at about 100 Hz: `sudo ping -i 0.01 <phone IP>` from a laptop, or a
   ping app on the iPhone pointed at the laptop.
5. On the laptop, run `tarang serve --config configs/home_pi.yaml --host 0.0.0.0`.
   Measure the node positions with a tape and edit them into the config first.

Offline: on a Pi, record with `sudo tcpdump -i wlan0 dst port 5500 -w cap.pcap`. On the laptop,
run `tarang check-pcap cap.pcap` (packets, rate, transmitters, grid), then
`tarang serve --pcap cap.pcap`.

Known pitfalls:

- Old parsers break after the nexmon_csi format change (magic 0x11111111 → 0x1111). Tarang
  reads both.
- 20 MHz frames captured on an 80 MHz channel look empty. Filter on the router's MAC.
- A single Pi has one antenna, so it gives no angle of arrival. The engine never claims AoA from
  a Pi.

## 2. TI IWR6843AOPEVM radar

1. Flash TI's **mmWave SDK 3.x+ out-of-box demo**. That is the format the parser reads: header,
   TLV 1 points, TLV 7 SNR. SDK 1.x/2.x images (for example older IWR1443 demos) and the People
   Tracking demo's compressed point cloud (TLV 1020) are not supported.
2. Connect USB. Two serial ports appear: CLI (115200) and data (921600).
3. Add to the config:
   ```yaml
   nodes: [{id: radar1, kind: radar, position: [2.0, 0.05, 1.2], yaw_deg: 90}]
   sources: [{type: ti_radar, sensor_id: radar1, data_port: COM5, cli_port: COM4, cfg_file: my.cfg}]
   ```
   Set `yaw_deg` to the direction the antenna faces, in the room frame (0 = +x).

## 3. RTL-SDR: cellular (LTE) channel sensing, receive only

An RTL-SDR Blog V4 tunes up to about 1.7 GHz. Of the Indian LTE bands, these are in reach:

| Operator | LTE band | Downlink | RTL-SDR |
|---|---|---|---|
| Jio | 5 | 869–894 MHz | yes |
| Airtel / Vi | 8 | 925–960 MHz | yes |
| Airtel / Jio | 3 | 1805–1880 MHz | no (above range) |
| Airtel / Jio | 40 | 2300–2400 MHz (TDD) | no |
| 5G n78 | — | 3.3–3.6 GHz | no (needs HackRF / bladeRF / USRP) |

1. Find the exact downlink frequency (EARFCN) of your serving cell. Use a cell-info app on the
   S23 (for example "Network Cell Info" or the hidden phone-info menu), or sweep the band with
   SDR++ / `rtl_power` and look for 5/10/20 MHz-wide humps.
2. Capture the carrier's centre: `rtl_sdr -f <centre Hz> -s 1920000 -g 30 -n 19200000 cell.cu8`
   (10 s).
3. Run `tarang lte-scan cell.cu8`. A PSS metric above 0.3 and a channel SNR above 10 dB is a
   good lock.
4. Run `tarang serve --lte-file cell.cu8 --lte-freq <Hz>`, or `--lte-live` for real time.

Place the SDR antenna near where people sit. The body effects that Tarang measures are
strongest within a few metres of the receiving antenna.

### Older power-only mode

```yaml
nodes: [{id: lte, kind: cellular, position: [2.0, 1.7, 1.0]}]
sources: [{type: cellular_sdr, sensor_id: lte, center_freq_hz: 739e6}]     # pip install pyrtlsdr
```

Pick a downlink frequency of your local carrier; the S23's cell-info apps show the band. One
RTL-SDR gives power and a fluctuation spectrum. True passive radar needs a second, coherent
reference channel, for example a KrakenSDR.

## 4. ESP32 (later)

Either RuView's `esp32-csi-node` firmware, which sends ADR-018 UDP to port 5500 (same `udp`
source; map `esp<node_id>` to a link), or Espressif `esp-csi` over serial (`esp32_serial`
source).
