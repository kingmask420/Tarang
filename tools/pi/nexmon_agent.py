#!/usr/bin/env python3
"""Run on each Raspberry Pi with nexmon_csi active. Streams CSI to the Tarang server.

    sudo python3 nexmon_agent.py --server 192.168.1.50 --node pi3b [--iface wlan0]

It runs `tcpdump` on the interface, pulls each nexmon_csi UDP payload (port 5500) out of the
pcap stream, prefixes it with the node id and a Pi timestamp (RFS1 wrapper) and sends it to the
server's UDP port. Pure standard library - nothing to install on the Pi besides tcpdump.
Also usable offline:  --pcap capture.pcap  (replays a file instead of tcpdump).
"""
import argparse
import socket
import struct
import subprocess
import sys
import time

MAGIC_NEW, MAGIC_OLD = 0x1111, 0x11111111


def pcap_stream(fh):
    hdr = fh.read(24)
    if len(hdr) < 24:
        return
    endian = "<" if hdr[:4] in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    nano = hdr[:4] in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    linktype = struct.unpack(endian + "I", hdr[20:24])[0]
    while True:
        ph = fh.read(16)
        if len(ph) < 16:
            return
        sec, frac, incl, _ = struct.unpack(endian + "IIII", ph)
        pkt = fh.read(incl)
        yield sec + frac * (1e-9 if nano else 1e-6), linktype, pkt


def udp_payload(pkt, linktype, port=5500):
    off = {1: 14, 113: 16, 276: 20, 101: 0}.get(linktype)
    if off is None or len(pkt) < off + 28:
        return None
    if linktype == 1 and pkt[12:14] != b"\x08\x00":
        return None
    if pkt[off] >> 4 != 4 or pkt[off + 9] != 17:
        return None
    ihl = (pkt[off] & 0x0F) * 4
    u = off + ihl
    dport, ulen = struct.unpack(">HH", pkt[u + 2:u + 6])
    if dport != port:
        return None
    return pkt[u + 8: u + ulen if ulen >= 8 else len(pkt)]


def is_nexmon(pl):
    return len(pl) >= 18 + 256 and (struct.unpack_from("<H", pl)[0] == MAGIC_NEW or
                                    struct.unpack_from("<I", pl)[0] == MAGIC_OLD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="IP of the laptop running `tarang serve --udp`")
    ap.add_argument("--port", type=int, default=5500)
    ap.add_argument("--node", required=True, help="node id, e.g. pi3b (matches a link in the config)")
    ap.add_argument("--iface", default="wlan0")
    ap.add_argument("--pcap", help="replay a pcap file instead of live tcpdump")
    ap.add_argument("--mac", help="only forward CSI from this transmitter MAC")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    nid = args.node.encode()[:255]
    want_mac = bytes(int(x, 16) for x in args.mac.split(":")) if args.mac else None
    if args.pcap:
        fh, proc = open(args.pcap, "rb"), None
    else:
        proc = subprocess.Popen(["tcpdump", "-i", args.iface, "-U", "-s", "0", "-w", "-", "dst", "port", "5500"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        fh = proc.stdout
    sent, t_last = 0, time.time()
    try:
        for ts, lt, pkt in pcap_stream(fh):
            pl = udp_payload(pkt, lt)
            if not pl or not is_nexmon(pl):
                continue
            if want_mac and pl[4:10] != want_mac:     # MAC sits at byte 4 in both formats
                continue
            msg = b"RFS1" + bytes([len(nid)]) + nid + struct.pack("<d", ts) + pl
            try:
                sock.sendto(msg, (args.server, args.port))
            except OSError as e:          # e.g. network unreachable: keep capturing, retry next packet
                print(f"[{args.node}] send failed: {e}", file=sys.stderr)
                time.sleep(0.5)
                continue
            sent += 1
            if args.pcap:
                time.sleep(0.002)
            if time.time() - t_last > 5:
                print(f"[{args.node}] forwarded {sent} CSI packets", file=sys.stderr)
                t_last = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        if proc:
            proc.terminate()
    print(f"[{args.node}] done, forwarded {sent} packets", file=sys.stderr)


if __name__ == "__main__":
    main()
