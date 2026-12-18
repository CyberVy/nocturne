"""Dataset download, metadata parsing, and PyTorch sequence dataset utilities."""

from nocturne.data.maestro import (
    MAESTRO_CSV_NAME,
    MAESTRO_DIR_NAME,
    MAESTRO_MIDI_URL,
    VALID_SPLITS,
    MaestroTrack,
    download_maestro,
    filter_tracks_by_split,
    load_maestro_metadata,
    resolve_maestro_root,
    summarize_splits,
)

__all__ = [
    "MAESTRO_CSV_NAME",
    "MAESTRO_DIR_NAME",
    "MAESTRO_MIDI_URL",
    "VALID_SPLITS",
    "MaestroTrack",
    "download_maestro",
    "filter_tracks_by_split",
    "load_maestro_metadata",
    "resolve_maestro_root",
    "summarize_splits",
]
