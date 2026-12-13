"""Live acquisition from the VL53L8CH CNH ZeroMQ V2 publisher (Qt-free).

* :mod:`.protocol` - message decoding/validation and ``GET_CONFIG`` (docs/VL53L8CH_CNH_ZMQ_V2_Client_Protocol_Reference.md);
* :mod:`.frames` - live frame objects, the rolling history buffer and conversion to :class:`~cupheight.io.Recording`;
* :mod:`.client` - background receiver thread (CONFIG cache, sequence gaps, publisher restarts, reconnects);
* :mod:`.tray` - empty-tray capture, validation and persistence (replaces ``recordings/base_black_*``);
* :mod:`.engine` - incremental Study 2 pipeline over the live history;
* :mod:`.headless` - console mode.
"""
