#!/usr/bin/env bash
# Configure an already-installed nexmon_csi on a Raspberry Pi (3B+/4/5, BCM43455c0) to capture
# CSI from ONE transmitter on a fixed channel, then start the Tarang agent.
#
# Install nexmon_csi first by following https://github.com/seemoo-lab/nexmon_csi (pick the
# instructions matching your kernel; recent kernels no longer need the patched driver).
# Check `mcp`/`makecsiparams` and `nexutil` exist before running this.
#
#   sudo ./setup_nexmon_csi.sh <channel/bw> <transmitter MAC> <server IP> <node id>
#   sudo ./setup_nexmon_csi.sh 36/80 aa:bb:cc:dd:ee:ff 192.168.1.50 pi3b
#
# The channel must match the router you sniff (5 GHz, 80 MHz gives 256 subcarriers). Something
# has to transmit steadily: e.g. ping the router from a phone or laptop at 100 Hz
# (`ping -i 0.01 <router>` on Linux/macOS needs sudo below 0.2 s).
set -euo pipefail
CHBW=${1:?channel/bandwidth, e.g. 36/80}
MAC=${2:?transmitter MAC to capture}
SERVER=${3:?Tarang server IP}
NODE=${4:?node id, e.g. pi3b}
HERE="$(cd "$(dirname "$0")" && pwd)"

MCP=$(command -v mcp || command -v makecsiparams || true)
[ -z "$MCP" ] && { echo "makecsiparams (mcp) not found - install nexmon_csi first"; exit 1; }

echo "== stopping services that hop channels"
systemctl stop wpa_supplicant 2>/dev/null || true
pkill wpa_supplicant 2>/dev/null || true

PARAMS=$($MCP -c "$CHBW" -C 1 -N 1 -m "$MAC" -b 0x88)
echo "== CSI params: $PARAMS"
ip link set wlan0 up
nexutil -Iwlan0 -s500 -b -l34 -v"$PARAMS"
iw dev wlan0 interface add mon0 type monitor 2>/dev/null || true
ip link set mon0 up

echo "== quick check (5 s): CSI packets seen on wlan0"
timeout 5 tcpdump -i wlan0 dst port 5500 -c 50 2>/dev/null | wc -l || true

echo "== forwarding CSI to $SERVER as node $NODE (Ctrl-C to stop)"
exec python3 "$HERE/nexmon_agent.py" --server "$SERVER" --node "$NODE" --iface wlan0
