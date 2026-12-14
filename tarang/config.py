"""Scene configuration: room geometry, sensor nodes, links and processing settings.

Loaded from YAML (see configs/*.yaml). Coordinates are metres, x along the room width,
y along the depth, z up, origin at a floor corner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class Node:
    id: str
    kind: str                 # wifi | radar | cellular
    position: List[float]     # [x, y, z]
    yaw_deg: float = 0.0      # boresight direction for radars (0 = +x)


@dataclass
class Link:
    id: str
    tx: str
    rx: str


@dataclass
class Room:
    width: float = 5.0
    depth: float = 4.0
    height: float = 2.7
    # interior walls / large objects as 2D segments [x1, y1, x2, y2]
    obstacles: List[List[float]] = field(default_factory=list)

    def walls(self) -> List[List[float]]:
        w, d = self.width, self.depth
        return [[0, 0, w, 0], [w, 0, w, d], [w, d, 0, d], [0, d, 0, 0]] + list(self.obstacles)


@dataclass
class RadioSettings:
    center_freq_hz: float = 5.21e9    # 5 GHz channel 42 (80 MHz) - what Nexmon on the Pi captures
    bandwidth_hz: float = 80e6
    n_subcarriers: int = 256
    packet_rate_hz: float = 100.0


@dataclass
class ProcessingSettings:
    window_s: float = 3.0             # motion / presence window
    vitals_window_s: float = 30.0     # breathing / heart-rate window
    rti_cell_m: float = 0.15
    rti_excess_path_m: float = 0.10   # ellipse width for the RTI weight model
    rti_reg: float = 2.0
    presence_threshold: float = 6.0   # 0.15-2 Hz energy vs noise floor that counts as presence
    motion_threshold: float = 4.0     # 2-30 Hz energy vs noise floor that counts as motion
    publish_hz: float = 10.0


@dataclass
class SceneConfig:
    name: str = "default"
    room: Room = field(default_factory=Room)
    nodes: List[Node] = field(default_factory=list)
    links: List[Link] = field(default_factory=list)
    radio: RadioSettings = field(default_factory=RadioSettings)
    processing: ProcessingSettings = field(default_factory=ProcessingSettings)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    pose_model: Optional[str] = None

    def node(self, node_id: str) -> Node:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(f"unknown node {node_id!r}")

    @staticmethod
    def load(path: str | Path) -> "SceneConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return SceneConfig.from_dict(raw)

    @staticmethod
    def from_dict(raw: Dict[str, Any]) -> "SceneConfig":
        cfg = SceneConfig(name=raw.get("name", "default"))
        if "room" in raw:
            cfg.room = Room(**raw["room"])
        cfg.nodes = [Node(**n) for n in raw.get("nodes", [])]
        cfg.links = [Link(**l) for l in raw.get("links", [])]
        if "radio" in raw:
            cfg.radio = RadioSettings(**raw["radio"])
        if "processing" in raw:
            cfg.processing = ProcessingSettings(**raw["processing"])
        cfg.sources = raw.get("sources", [])
        cfg.pose_model = raw.get("pose_model")
        ids = {n.id for n in cfg.nodes}
        for l in cfg.links:
            if l.tx not in ids or l.rx not in ids:
                raise ValueError(f"link {l.id} references unknown node")
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "room": {"width": self.room.width, "depth": self.room.depth, "height": self.room.height,
                     "obstacles": self.room.obstacles},
            "nodes": [n.__dict__ for n in self.nodes],
            "links": [l.__dict__ for l in self.links],
            "radio": self.radio.__dict__,
            "processing": self.processing.__dict__,
            "sources": self.sources,
            "pose_model": self.pose_model,
        }


def default_config() -> SceneConfig:
    """5 x 4 m room, four WiFi nodes in the corners (6 links) plus one radar on a wall."""
    raw = {
        "name": "demo-room",
        "room": {"width": 5.0, "depth": 4.0, "height": 2.7, "obstacles": [[3.2, 2.6, 4.4, 2.6]]},
        "nodes": [
            {"id": "pi3b", "kind": "wifi", "position": [0.2, 0.2, 1.0]},
            {"id": "pi5", "kind": "wifi", "position": [4.8, 0.2, 1.0]},
            {"id": "esp1", "kind": "wifi", "position": [4.8, 3.8, 1.0]},
            {"id": "router", "kind": "wifi", "position": [0.2, 3.8, 1.0]},
            {"id": "radar1", "kind": "radar", "position": [2.5, 0.05, 1.2], "yaw_deg": 90.0},
            {"id": "lte", "kind": "cellular", "position": [2.5, 2.0, 2.5]},
        ],
        "links": [
            {"id": "router-pi3b", "tx": "router", "rx": "pi3b"},
            {"id": "router-pi5", "tx": "router", "rx": "pi5"},
            {"id": "router-esp1", "tx": "router", "rx": "esp1"},
            {"id": "pi3b-pi5", "tx": "pi3b", "rx": "pi5"},
            {"id": "pi3b-esp1", "tx": "pi3b", "rx": "esp1"},
            {"id": "pi5-esp1", "tx": "pi5", "rx": "esp1"},
        ],
        "sources": [{"type": "simulator", "people": 2, "radar": True, "cellular": True}],
    }
    return SceneConfig.from_dict(raw)
