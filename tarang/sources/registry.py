"""Build sources from the `sources:` list of a scene config."""
from __future__ import annotations

from typing import Any, Dict, List

from ..config import SceneConfig
from .base import Source


def build_source(spec: Dict[str, Any], cfg: SceneConfig) -> Source:
    spec = dict(spec)
    kind = spec.pop("type")
    if kind == "simulator":
        from .simulator import SimulatorSource
        return SimulatorSource(cfg, **spec)
    if kind == "nexmon_pcap":
        from .nexmon import NexmonPcapSource
        return NexmonPcapSource(**spec)
    if kind == "udp":
        from .nexmon import UdpIngestSource
        return UdpIngestSource(**spec)
    if kind == "esp32_serial":
        from .esp32 import Esp32SerialSource
        return Esp32SerialSource(**spec)
    if kind == "ti_radar":
        from .ti_radar import TiRadarSource
        return TiRadarSource(**spec)
    if kind == "cellular_sdr":
        from .cellular import CellularSdrSource
        return CellularSdrSource(**spec)
    if kind == "lte_csi":
        from .lte import LteCsiSource
        return LteCsiSource(**spec)
    if kind == "mmfi":
        from .mmfi import MMFiReplaySource
        return MMFiReplaySource(**spec)
    if kind == "recording":
        from ..record import RecordingSource
        return RecordingSource(**spec)
    raise ValueError(f"unknown source type {kind!r}")


def build_sources(cfg: SceneConfig) -> List[Source]:
    return [build_source(s, cfg) for s in cfg.sources]


SOURCE_TYPES = ["simulator", "nexmon_pcap", "udp", "esp32_serial", "ti_radar", "cellular_sdr", "lte_csi",
                "mmfi", "recording"]
