# VL53L8CH CNH ZeroMQ V2 Client Protocol Reference

**Protocol schema:** `vl53l8ch.cnh.v2`  
**Publisher implementation:** `vl53lmz_cnh_zmq_v2.c`  
**Primary data socket:** `tcp://<publisher-host>:5555` (`PUB`)  
**Configuration service:** `tcp://<publisher-host>:5556` (`REP`)  
**Frame topic:** `VL53L8CH/CNH/V2/FRAME`  
**Configuration topic:** `VL53L8CH/CNH/V2/CONFIG`

This document is the client-side reference for the ZeroMQ protocol implemented by `vl53lmz_cnh_zmq_v2.c`. It is intended to be sufficient for implementing viewers, recorders, analysis tools, bridges, and other clients without requiring the client developer to read the publisher source.

The protocol carries two kinds of information:

1. **CONFIG messages**: relatively static sensor, ranging, CNH, device, and calibration information.
2. **FRAME messages**: one multipart message for each acquired sensor frame, containing JSON metadata plus typed binary arrays.

The publisher also exposes a request/reply service so a client that starts after the publisher can obtain the current CONFIG immediately.

---

## 1. Protocol design goals

The V2 protocol is designed around several principles:

- Each sensor frame is one ZeroMQ multipart message.
- Binary sensor arrays are sent in native numeric form rather than serialized to JSON.
- JSON metadata describes the schema, dimensions, data types, and binary-part names.
- Clients should locate binary parts by **name** using the JSON `parts` table instead of assuming fixed multipart indexes.
- Common V1 array names are preserved for the CNH visualization path.
- The complete standard `VL53LMZ_ResultsData` output set is transmitted.
- Parsed CNH histogram and ambient values are transmitted as integer + scaler pairs.
- The complete CNH output block is also included as an opaque binary part for archival/future interpretation.
- Static calibration and CNH configuration data are sent in CONFIG messages instead of being duplicated in every frame.
- `config_id` associates every FRAME with the CONFIG that describes it.
- Frame loss can be detected using the 64-bit publisher `sequence` and the sensor's 8-bit `stream_count`.

---

# 2. Socket architecture

The publisher creates two independent ZeroMQ sockets.

## 2.1 Live PUB socket

Publisher binds:

```text
tcp://*:5555
```

Clients connect to:

```text
tcp://<publisher-host>:5555
```

Socket pattern:

```text
publisher: ZMQ_PUB
client:    ZMQ_SUB
```

Two topics are published on this socket:

```text
VL53L8CH/CNH/V2/CONFIG
VL53L8CH/CNH/V2/FRAME
```

A client that wants both should subscribe to the common prefix:

```text
VL53L8CH/CNH/V2/
```

A frame-only client may subscribe only to:

```text
VL53L8CH/CNH/V2/FRAME
```

A configuration-only client may subscribe only to:

```text
VL53L8CH/CNH/V2/CONFIG
```

### Important PUB/SUB delivery property

This is a **live best-effort stream**, not a durable message queue.

The publisher sets:

```text
ZMQ_SNDHWM = 3
ZMQ_LINGER = 0
```

The deliberately small send high-water mark prevents a slow subscriber from causing a large backlog of stale sensor frames. The consequence is important:

> A subscriber that cannot keep up can lose complete messages.

Therefore:

- Do not assume every published frame will be delivered.
- Detect missing frames using `sequence`.
- A recording client that must minimize loss should keep its receive path extremely lightweight and hand data to a separate writer thread/process.
- If absolutely zero-loss acquisition is a hard requirement, the current PUB/SUB transport policy should be reconsidered; no client implementation can turn this best-effort PUB stream into a guaranteed-delivery channel after frames have been dropped.

ZeroMQ multipart message boundaries are preserved. A client receives an entire FRAME or CONFIG multipart message, not binary parts interleaved with another message.

---

## 2.2 Configuration REP socket

Publisher binds:

```text
tcp://*:5556
```

Clients connect to:

```text
tcp://<publisher-host>:5556
```

Socket pattern:

```text
publisher: ZMQ_REP
client:    ZMQ_REQ
```

The supported request is a **single-part** byte message containing exactly:

```text
GET_CONFIG
```

The publisher tolerates trailing spaces, CR, and LF, but clients should send the exact command above.

For a valid request, the REP reply is the same multipart CONFIG message used on the PUB socket:

```text
part 0  topic
part 1  JSON metadata
part 2  offset calibration
part 3  xtalk calibration
part 4  raw CNH configuration structure
```

For an unsupported request, the reply is a **single-part JSON error**, not a CONFIG multipart message:

```json
{
  "schema": "vl53l8ch.cnh.v2",
  "message_type": "error",
  "error": "unsupported_request"
}
```

A robust configuration client must handle both reply forms.

### REQ retry behavior

A normal ZeroMQ `REQ` socket follows a strict send/receive state machine. If a request times out before a reply is received, the simplest robust retry strategy is:

1. close that REQ socket with `LINGER=0`;
2. create a new REQ socket;
3. reconnect;
4. retry `GET_CONFIG`.

Do not repeatedly call `send()` on the same ordinary REQ socket after a timed-out receive unless you deliberately configure and understand the relaxed REQ behavior.

---

# 3. Recommended client startup sequence

A general-purpose client should use the following sequence:

```text
1. Create SUB socket.
2. Subscribe to VL53L8CH/CNH/V2/ or to the required topics.
3. Connect SUB to tcp://<host>:5555.
4. Obtain CONFIG using REQ/REP on tcp://<host>:5556.
5. Validate schema and cache CONFIG by config_id.
6. Begin processing SUB messages.
7. Accept periodic CONFIG messages and refresh the cache.
8. For each FRAME, require a matching CONFIG config_id.
```

Connecting the SUB before requesting configuration reduces the startup window during which live messages cannot be queued for the client. It does not make PUB/SUB lossless.

If a FRAME arrives for a `config_id` that the client does not have, the client should either:

- temporarily buffer the frame and request the current CONFIG, or
- discard the frame, request CONFIG, and resume once a matching configuration is available.

For a live viewer, discarding is usually appropriate. For a recorder, short buffering is preferable, subject to memory limits.

---

# 4. CONFIG publication behavior

The publisher sends CONFIG in three ways:

1. **Initial PUB CONFIG** after the sensor is configured and streaming begins.
2. **Periodic PUB CONFIG** every 25 FRAME sequence numbers.
3. **On-demand REP CONFIG** in response to `GET_CONFIG`.

With the current 5 Hz configuration, 25 frames is approximately 5 seconds, but clients should treat **25 frames**, not 5 seconds, as the actual protocol behavior.

The periodic CONFIG is sent immediately before the corresponding frame whose sequence is divisible by 25, excluding sequence 0. For example:

```text
CONFIG initial
FRAME sequence=0
...
FRAME sequence=24
CONFIG periodic
FRAME sequence=25
...
FRAME sequence=49
CONFIG periodic
FRAME sequence=50
```

The current implementation initializes:

```text
config_id = 1
```

and does not change configuration during that publisher process. Clients should nevertheless implement `config_id` generically so future publisher versions can increment it when configuration changes.

`config_id` is not globally unique. It resets when the publisher process restarts.

---

# 5. General multipart-message rules

Both CONFIG and FRAME messages use this convention:

```text
part 0 = ASCII topic bytes
part 1 = UTF-8 JSON metadata
part 2+ = binary payloads described by metadata["parts"]
```

Neither the topic nor JSON part includes a terminating NUL byte.

Every binary descriptor has this form:

```json
{
  "index": 7,
  "name": "histogram_raw",
  "dtype": "<i4",
  "shape": [8, 8, 18]
}
```

The `index` is the index in the **entire ZeroMQ multipart message**, including topic at 0 and JSON metadata at 1.

## 5.1 Clients must decode by name

Do this:

```python
part_desc = {d["name"]: d for d in metadata["parts"]}
desc = part_desc["histogram_raw"]
payload = parts[desc["index"]]
```

Do not build V2 clients around assumptions such as:

```python
histogram_raw = parts[7]
```

Although the current indexes are documented below, optional parts can change the final indexes and future compatible extensions may add more named parts.

## 5.2 Dtype notation

The protocol uses NumPy-style dtype strings:

| Dtype | Meaning |
|---|---|
| `u1` | unsigned 8-bit integer |
| `i1` | signed 8-bit integer |
| `<u2` | little-endian unsigned 16-bit integer |
| `<i2` | little-endian signed 16-bit integer |
| `<u4` | little-endian unsigned 32-bit integer |
| `<i4` | little-endian signed 32-bit integer |

The publisher explicitly requires a little-endian CPU and identifies the protocol as little-endian.

Clients must obey the dtype string even if the client CPU is big-endian.

## 5.3 Array order

Arrays are C-contiguous / row-major.

For an array described as:

```text
shape = [8, 8, 18]
```

use normal C-order reshape:

```python
arr = np.frombuffer(payload, dtype="<i4").reshape(8, 8, 18)
```

For multi-target arrays with:

```text
shape = [8, 8, targets_per_zone]
```

the last dimension is target index. Internally, ST results are indexed as:

```text
zone * targets_per_zone + target_index
```

---

# 6. CONFIG message reference

## 6.1 CONFIG multipart layout

A CONFIG success message contains exactly the following current parts:

| Part | Name | Dtype | Shape | Meaning |
|---:|---|---|---|---|
| 0 | topic | bytes | — | `VL53L8CH/CNH/V2/CONFIG` |
| 1 | metadata | UTF-8 JSON | — | CONFIG metadata |
| 2 | `offset_calibration_raw` | `u1` | `[488]` | Raw ST offset calibration buffer |
| 3 | `xtalk_calibration_raw` | `u1` | `[776]` | Raw ST crosstalk calibration buffer |
| 4 | `cnh_config_raw` | `u1` | runtime size | Raw bytes of `VL53LMZ_Motion_Configuration` |

The current source uses ST's constants `VL53LMZ_OFFSET_BUFFER_SIZE=488` and `VL53LMZ_XTALK_BUFFER_SIZE=776`.

The `cnh_config_raw` size is emitted in the CONFIG `parts` descriptor and should never be hard-coded by a client.

### Raw-configuration warning

`cnh_config_raw` is a raw in-memory C structure. It is intentionally auxiliary/version-specific. Its layout can depend on:

- the exact ST ULD version;
- the structure definition;
- compiler ABI and padding;
- build options.

Use the explicitly named JSON fields as the stable interpretation layer. Treat `cnh_config_raw` as an archival/debugging blob unless the client has the matching structure definition and ABI.

The two calibration arrays are also raw ST-format buffers. V2 preserves them but does not define a client-side interpretation of their internal bytes.

---

# 7. CONFIG JSON metadata

The root CONFIG object contains:

```text
schema
message_type
config_id
session_start_realtime_ns
uld_revision
endianness
publisher
pub_endpoint
config_endpoint
i2c_device
device
ranging
cnh
parts
```

## 7.1 Root fields

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | Must be `vl53l8ch.cnh.v2` |
| `message_type` | string | `config` |
| `config_id` | integer | Configuration identifier referenced by FRAME messages |
| `session_start_realtime_ns` | integer | Publisher-side `CLOCK_REALTIME` timestamp captured near process/session startup |
| `uld_revision` | string | ST ULD revision; current source uses `VL53LMZ_2.0.16` |
| `endianness` | string | `little` |
| `publisher` | string | `vl53lmz_cnh_zmq_v2` |
| `pub_endpoint` | string | Publisher bind endpoint, currently `tcp://*:5555` |
| `config_endpoint` | string | CONFIG service bind endpoint, currently `tcp://*:5556` |
| `i2c_device` | string | Publisher-side Linux I2C device, currently `/dev/i2c-2` |
| `device` | object | Device/ULD state |
| `ranging` | object | Standard ranging configuration/readback |
| `cnh` | object | CNH configuration |
| `parts` | array | Binary CONFIG payload descriptors |

`session_start_realtime_ns` is not the exact first-sensor-exposure timestamp. It is captured by the publisher before sensor initialization completes. It is useful as a session/restart discriminator.

A value of 0 for a publisher timestamp means the underlying `clock_gettime()` call failed.

---

# 8. CONFIG `device` object

Fields:

| Field | Type | Meaning |
|---|---|---|
| `device_id` | integer | Device ID read by the ULD |
| `revision_id` | integer | Device revision ID |
| `module_type` | integer | ST module-type code |
| `i2c_address` | integer | Current ULD platform address; default is `0x52` (82 decimal) |
| `data_read_size` | integer | ULD result-data read size for the active output configuration |

ST ULD module-type constants used by this ULD are:

| Value | Meaning |
|---:|---|
| 0 | L5 |
| 1 | L7 |
| 2 | L8 |
| 255 | unknown |

Clients should preserve unknown future values rather than treating them as fatal unless the application requires a specific module type.

---

# 9. CONFIG `ranging` object

Current fields:

```text
rows
cols
zones
targets_per_zone
configured_resolution
configured_ranging_mode
configured_ranging_hz
configured_integration_time_ms
readback_power_mode
readback_resolution
readback_ranging_frequency_hz
readback_ranging_frequency_x256
readback_integration_time_ms
sharpener_percent
target_order
ranging_mode
external_sync_pin_enabled
glare_threshold_pc_x10
glare_max_range_mm
vhv_repeat_count
getter_error_mask
```

## 9.1 Geometry and build configuration

Current publisher values are:

```text
rows                 = 8
cols                 = 8
zones                = 64
configured_resolution= 64
targets_per_zone     = VL53LMZ_NB_TARGET_PER_ZONE
```

The current project build uses one target per zone, but clients should use the transmitted `targets_per_zone` and array shapes rather than assuming 1.

## 9.2 Configured values versus readback values

The publisher explicitly configures:

```text
resolution       = 8x8 / value 64
ranging_mode     = autonomous / value 3
ranging_hz       = 5
integration_time = 20 ms
```

It then calls the public ULD getter APIs and records readbacks.

For diagnostics, clients should prefer the readback when its getter succeeded and retain the configured value as the intended setting.

## 9.3 Getter failures

If a configuration getter fails:

- the associated readback value is `-1`;
- the corresponding bit in `getter_error_mask` is set.

Bit definitions:

| Bit | Hex mask | Getter/readback |
|---:|---:|---|
| 0 | `0x00000001` | power mode |
| 1 | `0x00000002` | resolution |
| 2 | `0x00000004` | integer-Hz ranging frequency |
| 3 | `0x00000008` | x256 ranging frequency |
| 4 | `0x00000010` | integration time |
| 5 | `0x00000020` | sharpener |
| 6 | `0x00000040` | target order |
| 7 | `0x00000080` | ranging mode |
| 8 | `0x00000100` | external sync pin |
| 9 | `0x00000200` | glare-filter configuration |
| 10 | `0x00000400` | VHV repeat count |

A robust client should not treat a CONFIG with a nonzero getter mask as malformed. Instead, mark the affected readbacks unavailable and use known configured fields where appropriate.

## 9.4 Enumerated ranging values

### Power mode

| Value | Meaning |
|---:|---|
| 0 | sleep |
| 1 | wakeup |
| 2 | deep sleep |

### Resolution

| Value | Meaning |
|---:|---|
| 16 | 4x4 |
| 64 | 8x8 |

### Target order

| Value | Meaning |
|---:|---|
| 1 | closest |
| 2 | strongest |

The publisher does not explicitly set target order in this program. Use the CONFIG `target_order` readback to determine the actual ordering. The ST ULD documentation identifies strongest as the default.

### Ranging mode

| Value | Meaning |
|---:|---|
| 1 | continuous |
| 3 | autonomous |

The current publisher explicitly configures autonomous mode.

## 9.5 Fractional frequency

`readback_ranging_frequency_x256` is frequency multiplied by 256.

Convert with:

```text
frequency_hz = readback_ranging_frequency_x256 / 256.0
```

If the associated getter-error bit is set, do not use this field.

## 9.6 Glare filter fields

`glare_threshold_pc_x10` is a percent value multiplied by 10. For example:

```text
25 -> 2.5 percent
```

`glare_max_range_mm` is the maximum range in millimeters for glare-filter operation.

## 9.7 VHV repeat count

`vhv_repeat_count` is the number of frames between temperature-compensation operations. The ST API defines 0 as disabled/default.

---

# 10. CONFIG `cnh` object

Fields:

```text
start_bin
num_bins
subsample
bin_width_mm
pulse_width_bins
min_distance_mm
max_distance_mm
data_bytes
ref_bin_offset
detection_threshold
extra_noise_sigma
null_den_clip_value
mem_update_mode
mem_update_choice
feature_length
sum_span
nb_of_temporal_accumulations
min_nb_for_global_detection
global_indicator_format_1
global_indicator_format_2
cnh_cfg
cnh_flex_shift
spare_3
nb_of_aggregates
map_id
```

## 10.1 Current CNH acquisition configuration

The current publisher configures:

```text
start_bin        = 0
num_bins         = 18
subsample        = 1
nb_of_aggregates = 64
```

It creates a 1x1 aggregation map covering the entire 8x8 sensor, so there is one CNH histogram per physical zone.

The publisher checks at startup that:

```text
nb_of_aggregates == 64
feature_length   == 18
```

and stops if those assumptions are not true. Therefore the current V2 implementation is specifically an 8x8 x 18 CNH stream.

## 10.2 CNH constants

The ST CNH plugin defines:

```text
bin_width_mm     = 37.5348
pulse_width_bins = 10
```

These values are repeated in CONFIG so recordings remain self-describing.

`min_distance_mm` and `max_distance_mm` are computed by ST's `vl53lmz_cnh_calc_min_max_distance()` for the active CNH configuration. Treat them as the ST helper's configured CNH distance bounds.

## 10.3 `map_id`

`map_id` is an array mapping sensor-zone indexes to CNH aggregate IDs.

For the current 1x1 8x8 map it is effectively one aggregate per zone, but clients should preserve and use `map_id` rather than assuming that will always be true in future protocols.

The protocol does not encode installation-specific board orientation. If a sensor is physically rotated, mirrored, or mounted upside-down, the client/application must apply the deployment-specific spatial transform.

## 10.4 CNH internal configuration fields

Fields such as:

```text
ref_bin_offset
cnh_cfg
mem_update_mode
...
```

are values from ST's `VL53LMZ_Motion_Configuration`, which is used by the CNH plugin. Preserve them for reproducibility.

Do not infer undocumented bit meanings for `cnh_cfg` unless the client uses the exact matching ST ULD/plugin definitions.

The current ST CNH initializer enables ambient-level storage, xtalk removal, invalid-bin zeroing, and reference-residual storage, while disabling ping-pong history and variance data.

---

# 11. FRAME message reference

Each completed sensor acquisition is published as one multipart FRAME.

The FRAME topic is:

```text
VL53L8CH/CNH/V2/FRAME
```

The first two parts are always:

```text
part 0 = topic
part 1 = FRAME JSON metadata
```

The remainder are binary arrays described by the JSON `parts` table.

The current publisher retains V1 common data as parts 2 through 8, then adds the complete standard ULD result arrays and the raw CNH block.

---

# 12. FRAME JSON metadata

Root fields currently include:

```text
schema
message_type
config_id
sequence
timestamp_ns
realtime_ns
monotonic_ns
stream_count
silicon_temp_degc
sensor
rows
cols
zones
bins
targets_per_zone
start_bin
subsample
ranging_hz
integration_ms
cnh_sensor_bytes
cnh_ref_residual_raw
cnh_ref_residual_fractional_bits
endianness
zone_order
normalization
motion              optional
parts
```

## 12.1 Core identity fields

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `vl53l8ch.cnh.v2` |
| `message_type` | string | `frame` |
| `config_id` | integer | CONFIG identifier that applies to this frame |
| `sequence` | integer | 64-bit publisher frame counter, starts at 0 for each process run |
| `stream_count` | integer | Sensor/ULD 8-bit stream counter |
| `sensor` | string | `VL53L8CH` |

## 12.2 Timestamp fields

The publisher samples two host clocks immediately before it builds and sends FRAME metadata:

```text
timestamp_ns
realtime_ns
monotonic_ns
```

`timestamp_ns` is currently an alias of `realtime_ns`; both contain the same value.

### `realtime_ns`

Source:

```text
CLOCK_REALTIME
```

Properties:

- nanoseconds since the system's real-time epoch;
- useful for wall-clock correlation;
- can move forward or backward if system time is adjusted;
- should not be used by itself to prove frame ordering.

### `monotonic_ns`

Source:

```text
CLOCK_MONOTONIC
```

Properties:

- suitable for elapsed-time calculations within the same publisher host/boot;
- not a wall-clock timestamp;
- not meaningful as a cross-host absolute time;
- normally does not jump when wall-clock time changes.

### Timestamp timing caveat

These are **publisher host timestamps**, not a sensor-provided photon/exposure timestamp. They are sampled after `vl53lmz_get_ranging_data()`, CNH extraction, and CNH parsing have occurred. Treat them as frame publication/acquisition-read timestamps rather than the exact optical measurement instant.

If a timestamp field is 0, the publisher's `clock_gettime()` call failed.

## 12.3 `sequence`

`sequence` is the primary transport-order counter.

It begins at 0 and increments once after each successfully executed publish call.

For consecutive delivered frames:

```text
expected_sequence = previous_sequence + 1
```

A gap indicates that the subscriber did not receive one or more publisher messages, whether because of PUB/SUB queue dropping, network/client interruption, reconnect behavior, or another delivery issue.

`sequence` resets when the publisher process restarts.

## 12.4 `stream_count`

The ULD's sensor stream counter is 8-bit and wraps naturally:

```text
... 253, 254, 255, 0, 1, 2 ...
```

Expected next value:

```text
expected_stream = (previous_stream + 1) & 0xff
```

Do not treat 255 -> 0 as loss.

Using `sequence` and `stream_count` together is valuable:

- **sequence gap**: the client missed published messages.
- **sequence contiguous, stream_count gap**: the publisher observed a discontinuity in the sensor stream while continuing to publish consecutive messages.
- **both contiguous**: normal acquisition/delivery.

## 12.5 Geometry/config repetition

FRAME repeats several small configuration values:

```text
rows
cols
zones
bins
targets_per_zone
start_bin
subsample
ranging_hz
integration_ms
```

This allows lightweight live clients to render basic data without repeatedly dereferencing every CONFIG field. CONFIG remains the authoritative complete configuration.

## 12.6 CNH reference residual

FRAME carries:

```text
cnh_ref_residual_raw
cnh_ref_residual_fractional_bits = 11
```

The ST CNH API describes this value as having 11 fractional bits. If a floating representation is desired:

```text
reference_residual = cnh_ref_residual_raw / 2^11
                   = cnh_ref_residual_raw / 2048.0
```

Preserve the raw value in archival storage.

## 12.7 Motion metadata

If `VL53LMZ_DISABLE_MOTION_INDICATOR` is **not** defined at publisher build time, FRAME JSON also contains:

```json
"motion": {
  "global_indicator_1": ...,
  "global_indicator_2": ...,
  "status": ...,
  "nb_of_detected_aggregates": ...,
  "nb_of_aggregates": ...
}
```

If motion output is compiled out, the `motion` object and `motion_indicator` binary array are absent.

Clients must not infer optional-part presence from a fixed total multipart length. Use the `parts` descriptor.

---

# 13. FRAME binary parts

The current binary descriptors are:

| Name | Current index | Dtype | Shape | Meaning |
|---|---:|---|---|---|
| `distance_mm` | 2 | `<i2` | `[8,8]` | Primary/target-0 distance view |
| `target_status` | 3 | `u1` | `[8,8]` | Primary/target-0 status view |
| `nb_targets` | 4 | `u1` | `[8,8]` | Number of detected targets per zone |
| `ambient_raw` | 5 | `<i4` | `[8,8]` | CNH ambient integer component |
| `ambient_scaler` | 6 | `i1` | `[8,8]` | CNH ambient scaler |
| `histogram_raw` | 7 | `<i4` | `[8,8,18]` | CNH histogram integer components |
| `histogram_scaler` | 8 | `i1` | `[8,8,18]` | CNH histogram scalers |
| `ambient_per_spad` | 9 | `<u4` | `[8,8]` | Standard ULD ambient result |
| `nb_spads_enabled` | 10 | `<u4` | `[8,8]` | Standard ULD enabled-SPAD count |
| `signal_per_spad` | 11 | `<u4` | `[8,8,T]` | Standard ULD signal result for every target |
| `range_sigma_mm` | 12 | `<u2` | `[8,8,T]` | Standard ULD range sigma |
| `distance_mm_all` | 13 | `<i2` | `[8,8,T]` | Standard ULD distance for every target |
| `reflectance` | 14 | `u1` | `[8,8,T]` | Standard ULD reflectance result |
| `target_status_all` | 15 | `u1` | `[8,8,T]` | Standard ULD status for every target |
| `motion_indicator` | 16, optional | `<u4` | `[32]` | Motion-indicator array |
| `cnh_raw_block` | 17 if motion, otherwise 16 | `u1` | `[N]` | Complete extracted CNH output block |

Where:

```text
T = targets_per_zone
N = cnh_sensor_bytes
```

Again, the **metadata descriptor is authoritative**. The numeric indexes above describe the current implementation, not the recommended parsing method.

---

# 14. Standard ranging data interpretation

V2 sends the standard ULD result arrays **without additional protocol-side conversion**. They are copied directly from `VL53LMZ_ResultsData`.

The ST ULD API describes the fields as:

| Field | ST API description |
|---|---|
| `silicon_temp_degc` | internal sensor silicon temperature |
| `ambient_per_spad` | ambient noise in kcps/spad |
| `nb_targets` | number of valid targets detected for each zone |
| `nb_spads_enabled` | number of SPADs enabled for the ranging measurement |
| `signal_per_spad` | returned signal in kcps/spad |
| `range_sigma_mm` | sigma of current distance in mm |
| `distance_mm_all` | measured distance in mm |
| `reflectance` | estimated reflectance in percent |
| `target_status_all` | measurement-validity/status code |

The protocol does not add a second layer of scaling to these ULD fields. If an application requires exact ST fixed-point semantics beyond the public ULD field descriptions, use the documentation/source for the `uld_revision` transmitted in CONFIG rather than inferring scaling from the wire dtype.

## 14.1 Target validity

The attached ST ULD header explicitly states that target-status values **5 and 9 mean ranging OK**.

A common primary-target validity test is therefore:

```python
valid = (
    ((target_status == 5) | (target_status == 9))
    & (nb_targets > 0)
)
```

Applications may impose additional domain-specific validity criteria.

## 14.2 Primary target versus all targets

`distance_mm` and `target_status` are convenience arrays containing target index 0 for each zone.

The publisher creates them using:

```text
idx = zone * targets_per_zone
```

Therefore target index 0 is whatever target the sensor/ULD places first under the configured `target_order`.

The complete per-target fields are:

```text
signal_per_spad
range_sigma_mm
distance_mm_all
reflectance
target_status_all
```

For the current one-target build, `distance_mm` and `distance_mm_all[:,:,0]` represent the same ULD target, and similarly for target status.

Client code should use the all-target arrays when it needs to remain correct if `targets_per_zone` is later increased.

---

# 15. CNH histogram interpretation

The CNH histogram is represented by two arrays:

```text
histogram_raw     int32 [8,8,18]
histogram_scaler  int8  [8,8,18]
```

The metadata explicitly defines normalization as:

```text
value = raw * 2**(-scaler)
```

A numerically stable NumPy implementation is:

```python
histogram = np.ldexp(
    histogram_raw.astype(np.float64),
    -histogram_scaler.astype(np.int32),
)
```

This is preferable to manually constructing large/small powers when scaler values vary.

The same normalization applies to CNH ambient:

```python
ambient = np.ldexp(
    ambient_raw.astype(np.float64),
    -ambient_scaler.astype(np.int32),
)
```

Preserve both raw and scaler values in archival storage whenever possible. The floating arrays can always be reconstructed later.

---

# 16. CNH bin ordering and spatial ordering

`histogram_raw` has shape:

```text
[row, column, bin]
```

with 8 rows, 8 columns, and 18 CNH feature bins in the current implementation.

The publisher identifies the order as:

```text
zone_order = "ST aggregate ID"
```

Internally, it stores each histogram at:

```text
aggregate_id * num_bins + bin
```

For the current 1x1 aggregation map, aggregate IDs correspond one-for-one to the 64 zones.

Use CONFIG `cnh.map_id` when building software intended to survive future aggregation-map changes.

## 16.1 CNH depth-bin configuration

For feature-bin index `k`, the source device histogram starts at:

```text
start_bin + k * subsample
```

When `subsample > 1`, a CNH feature bin represents a subsampled/combined span of source histogram bins as defined by ST's CNH implementation.

The current configuration is:

```text
start_bin = 0
subsample = 1
```

The ST plugin defines the fundamental bin spacing as 37.5348 mm, but clients that require precise physical ranging should use the appropriate ST CNH interpretation rather than assuming that a histogram feature index alone is a fully calibrated absolute distance estimate.

---

# 17. `cnh_raw_block`

The final FRAME binary payload is the complete CNH block extracted by:

```text
vl53lmz_results_extract_block(..., VL53LMZ_CNH_DATA_IDX, ...)
```

V2 transmits the contents of that returned CNH buffer byte-for-byte as `cnh_raw_block`.

Important properties:

- `cnh_raw_block` is **not required** for normal histogram visualization because parsed histogram/ambient arrays are already provided.
- It is valuable for archival reproducibility and future parsers.
- Its internal structure is tied to the matching ST CNH implementation and configuration.
- Its length is dynamic and is given by both:
  - FRAME metadata `cnh_sensor_bytes`; and
  - the `cnh_raw_block` part descriptor shape.
- Do not hard-code its size.

The ST CNH implementation's persistent block contains headers and current feature/ambient data, and can optionally contain other sections depending on CNH configuration flags. The current CNH initialization disables variance and ping-pong history.

---

# 18. Robust binary-part validation

Before interpreting a part, a robust client should validate all of the following:

1. `schema == "vl53l8ch.cnh.v2"`.
2. `message_type` matches the topic.
3. Every descriptor has a unique `name`.
4. Every descriptor has a valid integer `index`.
5. `index < len(parts)`.
6. Dtype is supported.
7. Shape contains nonnegative integer dimensions.
8. Payload length equals:

```text
product(shape) * dtype.itemsize
```

9. Required names for that client are present.
10. Unknown extra names are tolerated unless the application explicitly forbids them.

For example:

```python
expected_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
if len(parts[index]) != expected_bytes:
    raise ProtocolError(...)
```

A recorder intended for long-term forward compatibility should preserve unknown named parts rather than silently discard them.

---

# 19. Configuration association and publisher restarts

Every FRAME carries `config_id`.

Do not use `config_id` alone as a globally unique configuration identity because the current publisher resets it to 1 at each process startup.

A practical session identity is based on at least:

```text
publisher identity/host
session_start_realtime_ns
```

with `config_id` scoped inside that session.

A client should detect a publisher restart when one or more of these occur:

- `sequence` unexpectedly resets/decreases;
- a newly fetched CONFIG has a different `session_start_realtime_ns`;
- the TCP connection disappears and reconnects, followed by a new session CONFIG.

After a detected restart:

1. clear or close the old session state;
2. fetch CONFIG again;
3. reset sequence and stream-count continuity checks;
4. start a new recording/session segment if writing to disk.

---

# 20. Recording-client architecture

A recorder should separate **receiving** from **disk I/O**.

Recommended structure:

```text
ZMQ receive thread/process
    |
    | validate metadata and minimal headers
    v
bounded in-memory queue
    |
    v
storage writer thread/process
    |
    v
HDF5 / other storage
```

The receive loop should avoid:

- compression;
- expensive visualization;
- logging large arrays;
- blocking filesystem operations;
- synchronous database writes.

At the publisher's current 5 Hz rate the payload volume is modest, but the publisher's send HWM is only three messages. A client stall of only several frame intervals can therefore produce sequence gaps.

## 20.1 What “record all frames” means with this publisher

A recorder can verify completeness but cannot guarantee it after the fact.

For every accepted FRAME, store at minimum:

```text
session identity
config_id
sequence
stream_count
realtime_ns
monotonic_ns
all required binary arrays
```

Record sequence gaps explicitly in the output file/log.

If a project requires guaranteed zero-loss recording under arbitrary writer delays, change the transport architecture or publisher queue policy rather than relying only on the subscriber.

---

# 21. Recommended Python decoding utilities

The following code demonstrates protocol-driven decoding rather than hard-coded part indexes.

```python
import json
import math
import time

import numpy as np
import zmq

SCHEMA = "vl53l8ch.cnh.v2"
TOPIC_PREFIX = b"VL53L8CH/CNH/V2/"
TOPIC_CONFIG = b"VL53L8CH/CNH/V2/CONFIG"
TOPIC_FRAME = b"VL53L8CH/CNH/V2/FRAME"


class ProtocolError(RuntimeError):
    pass


def _decode_json(payload: bytes) -> dict:
    try:
        obj = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise ProtocolError(f"Invalid metadata JSON: {exc}") from exc

    if not isinstance(obj, dict):
        raise ProtocolError("Metadata root must be a JSON object")

    return obj


def decode_multipart(parts):
    if len(parts) < 2:
        raise ProtocolError(f"Message has only {len(parts)} parts")

    topic = parts[0]
    metadata = _decode_json(parts[1])

    if metadata.get("schema") != SCHEMA:
        raise ProtocolError(
            f"Unsupported schema: {metadata.get('schema')!r}"
        )

    message_type = metadata.get("message_type")

    if topic == TOPIC_CONFIG and message_type != "config":
        raise ProtocolError("CONFIG topic has non-config metadata")

    if topic == TOPIC_FRAME and message_type != "frame":
        raise ProtocolError("FRAME topic has non-frame metadata")

    descriptors = metadata.get("parts")
    if not isinstance(descriptors, list):
        raise ProtocolError("metadata.parts must be a list")

    arrays = {}
    desc_by_name = {}
    used_indexes = set()

    for desc in descriptors:
        if not isinstance(desc, dict):
            raise ProtocolError("Each part descriptor must be an object")

        name = desc.get("name")
        index = desc.get("index")
        dtype_text = desc.get("dtype")
        shape_raw = desc.get("shape")

        if not isinstance(name, str) or not name:
            raise ProtocolError("Invalid part name")
        if name in desc_by_name:
            raise ProtocolError(f"Duplicate part name: {name}")

        if not isinstance(index, int) or index < 2:
            raise ProtocolError(f"Invalid index for {name}: {index}")
        if index in used_indexes:
            raise ProtocolError(f"Duplicate part index: {index}")
        if index >= len(parts):
            raise ProtocolError(
                f"Part {name} requests index {index}, "
                f"but message has {len(parts)} parts"
            )

        try:
            dtype = np.dtype(dtype_text)
        except Exception as exc:
            raise ProtocolError(
                f"Unsupported dtype for {name}: {dtype_text!r}"
            ) from exc

        if not isinstance(shape_raw, list):
            raise ProtocolError(f"Invalid shape for {name}")

        shape = []
        for dim in shape_raw:
            if not isinstance(dim, int) or dim < 0:
                raise ProtocolError(
                    f"Invalid dimension in {name}: {dim!r}"
                )
            shape.append(dim)
        shape = tuple(shape)

        count = math.prod(shape)
        expected_bytes = count * dtype.itemsize
        payload = parts[index]

        if len(payload) != expected_bytes:
            raise ProtocolError(
                f"Payload size mismatch for {name}: "
                f"got {len(payload)} bytes, "
                f"expected {expected_bytes}"
            )

        array = np.frombuffer(payload, dtype=dtype).reshape(shape)

        desc_by_name[name] = desc
        used_indexes.add(index)
        arrays[name] = array

    return {
        "topic": topic,
        "metadata": metadata,
        "arrays": arrays,
        "descriptors": desc_by_name,
        "raw_parts": parts,
    }


def request_config(context, endpoint, timeout_ms=1500, attempts=3):
    last_error = None

    for attempt in range(attempts):
        sock = context.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        sock.connect(endpoint)

        try:
            sock.send(b"GET_CONFIG")
            parts = sock.recv_multipart()

            # Unsupported requests are returned as one-part JSON.
            if len(parts) == 1:
                error = _decode_json(parts[0])
                raise ProtocolError(f"CONFIG service error: {error}")

            decoded = decode_multipart(parts)
            if decoded["topic"] != TOPIC_CONFIG:
                raise ProtocolError(
                    f"GET_CONFIG returned topic {decoded['topic']!r}"
                )
            return decoded

        except (zmq.Again, ProtocolError) as exc:
            last_error = exc

        finally:
            sock.close(0)

        time.sleep(0.1 * (attempt + 1))

    raise RuntimeError(
        f"Unable to obtain CONFIG after {attempts} attempts: {last_error}"
    )


def decode_cnh(frame):
    arrays = frame["arrays"]

    raw = arrays["histogram_raw"]
    scaler = arrays["histogram_scaler"]
    ambient_raw = arrays["ambient_raw"]
    ambient_scaler = arrays["ambient_scaler"]

    histogram = np.ldexp(
        raw.astype(np.float64),
        -scaler.astype(np.int32),
    )

    ambient = np.ldexp(
        ambient_raw.astype(np.float64),
        -ambient_scaler.astype(np.int32),
    )

    return histogram, ambient
```

### Buffer-lifetime note

`np.frombuffer()` produces a view over the received Python `bytes` object. For immediate processing this is efficient. If arrays will be stored beyond the lifetime of the decoded message object, copied into another asynchronous queue, or mutated, make the ownership explicit, for example:

```python
array = np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
```

A recorder can also preserve the original immutable `bytes` objects and defer conversion.

---

# 22. Example robust subscriber loop

```python
import zmq

context = zmq.Context.instance()

host = "192.168.1.84"
pub_endpoint = f"tcp://{host}:5555"
config_endpoint = f"tcp://{host}:5556"

sub = context.socket(zmq.SUB)
sub.setsockopt(zmq.LINGER, 0)

# Choose the client-side HWM according to application needs.
# The publisher itself has SNDHWM=3, so a large client HWM does
# not by itself guarantee lossless delivery.
sub.setsockopt(zmq.RCVHWM, 100)
sub.setsockopt(zmq.SUBSCRIBE, TOPIC_PREFIX)
sub.connect(pub_endpoint)

current_config = request_config(context, config_endpoint)
configs = {
    int(current_config["metadata"]["config_id"]): current_config
}

last_sequence = None
last_stream = None

try:
    while True:
        parts = sub.recv_multipart()
        msg = decode_multipart(parts)

        if msg["topic"] == TOPIC_CONFIG:
            config_id = int(msg["metadata"]["config_id"])
            configs[config_id] = msg
            continue

        if msg["topic"] != TOPIC_FRAME:
            # Forward-compatible client: ignore unknown V2 topic.
            continue

        meta = msg["metadata"]
        config_id = int(meta["config_id"])

        if config_id not in configs:
            # Fetch synchronously or hand this work to another thread.
            cfg = request_config(context, config_endpoint)
            configs[int(cfg["metadata"]["config_id"])] = cfg

            if config_id not in configs:
                # Cannot safely interpret this frame's full configuration.
                continue

        sequence = int(meta["sequence"])
        stream = int(meta["stream_count"])

        if last_sequence is not None and sequence != last_sequence + 1:
            print(
                f"FRAME delivery gap: expected {last_sequence + 1}, "
                f"received {sequence}"
            )

        if last_stream is not None:
            expected_stream = (last_stream + 1) & 0xFF
            if stream != expected_stream:
                print(
                    f"Sensor stream gap: expected {expected_stream}, "
                    f"received {stream}"
                )

        last_sequence = sequence
        last_stream = stream

        histogram, cnh_ambient = decode_cnh(msg)

        distance = msg["arrays"]["distance_mm"]
        status = msg["arrays"]["target_status"]
        nb_targets = msg["arrays"]["nb_targets"]

        valid = (
            ((status == 5) | (status == 9))
            & (nb_targets > 0)
        )

        # Process, visualize, or enqueue for storage here.

finally:
    sub.close(0)
```

For a recorder, do not put slow storage operations directly at the final comment. Enqueue the decoded/raw frame to a dedicated writer.

---

# 23. Storage recommendations for clients

For archival recording, retain both raw and interpreted data where practical.

At minimum, a recording should preserve:

## Session/configuration

```text
complete CONFIG JSON
offset_calibration_raw
xtalk_calibration_raw
cnh_config_raw
```

## Every frame

```text
complete FRAME JSON
sequence
stream_count
realtime_ns
monotonic_ns
config_id
all desired standard ranging arrays
histogram_raw
histogram_scaler
ambient_raw
ambient_scaler
cnh_raw_block
```

This preserves enough information to reconstruct the floating CNH histogram later without committing the archival file to a particular floating-point conversion at acquisition time.

If using HDF5, keep an unlimited frame dimension and store `config_id` on every frame. Store CONFIG blobs once per distinct configuration ID/session.

---

# 24. Error and anomaly handling

A production client should handle the following conditions explicitly.

## 24.1 Malformed JSON

Action:

- reject the message;
- count/log the protocol error;
- continue receiving unless errors persist.

## 24.2 Wrong schema

Action:

- do not interpret V1/V3 data as V2;
- dispatch to another decoder if supported;
- otherwise reject.

## 24.3 Topic/message-type mismatch

Example:

```text
topic = .../FRAME
message_type = config
```

Action: reject as malformed.

## 24.4 Missing required binary part

A viewer might require only:

```text
histogram_raw
histogram_scaler
```

A full recorder may require every part.

Define client-specific required sets and reject/degrade accordingly.

## 24.5 Payload-size mismatch

Never reshape a payload that does not match descriptor byte size.

Action: reject the message as corrupt/incompatible.

## 24.6 Unknown additional fields/parts

For forward compatibility:

- ignore unknown JSON keys you do not need;
- preserve or ignore unknown named binary parts;
- do not reject merely because the publisher added a new optional field under the same compatible schema policy.

## 24.7 Missing CONFIG

Action:

- request `GET_CONFIG`;
- do not assume CONFIG 1 based only on current implementation;
- do not silently apply an old CONFIG to a frame with a different `config_id`.

## 24.8 Publisher restart

Action:

- detect sequence/session reset;
- obtain a fresh CONFIG;
- create a new recording segment/session.

## 24.9 Sequence gap

Action:

- count and log missing sequence numbers;
- mark the recording as incomplete over that interval;
- do not fabricate missing frames.

---

# 25. Compatibility and versioning rules for client authors

## 25.1 Validate both topic and schema

Topic versioning provides routing:

```text
VL53L8CH/CNH/V2/...
```

JSON schema provides message-format identity:

```text
vl53l8ch.cnh.v2
```

Validate both.

## 25.2 Do not hard-code total part count

Current FRAME has:

- 18 parts when motion output is enabled;
- 17 parts when motion output is disabled.

Future compatible extensions could add parts.

Use descriptors.

## 25.3 Do not hard-code target count

Use:

```text
metadata.targets_per_zone
CONFIG.ranging.targets_per_zone
part descriptor shapes
```

## 25.4 Do not hard-code raw CNH size

Use:

```text
cnh_sensor_bytes
parts[name="cnh_raw_block"].shape
```

## 25.5 Preserve unknown data where reasonable

Archival clients should preserve more than visualization clients. A viewer can safely ignore sigma, reflectance, and raw CNH if unused; a recorder should normally retain them.

## 25.6 Raw C blobs are not the stable API

The stable client-facing interpretation layer is JSON + named typed arrays.

Raw calibration, raw CNH configuration, and raw CNH output exist for completeness and future analysis, not as a replacement for the named protocol fields.

---

# 26. Current V2 versus V1 compatibility

V2 preserves the V1 **common binary names and logical layouts** for:

```text
distance_mm
target_status
nb_targets
ambient_raw
ambient_scaler
histogram_raw
histogram_scaler
```

and they remain parts 2 through 8 in the current V2 FRAME implementation.

However, V2 is not transparently wire-compatible with a V1 subscriber because:

- the topic changed from `/V1` to `/V2/FRAME`;
- V2 FRAME contains additional parts;
- V2 introduces CONFIG messages and `config_id`.

A migrated client should update the topic and decoder, ideally using the descriptor-driven parsing documented here.

---

# 27. Operational and security considerations

The current publisher binds both TCP sockets to all interfaces:

```text
tcp://*:5555
tcp://*:5556
```

The protocol itself adds no authentication, encryption, or authorization.

Therefore:

- use it on a trusted LAN or isolated development network;
- use host firewall rules where appropriate;
- do not assume `GET_CONFIG` is private;
- do not expose these ports directly to untrusted networks without an appropriate secure transport/tunnel or ZeroMQ security layer.

This is an operational concern rather than a binary-schema feature.

---

# 28. Client implementation checklist

A robust V2 client should satisfy all of the following:

- [ ] Connect to `tcp://<host>:5555` using SUB.
- [ ] Subscribe to the required V2 topic(s).
- [ ] Use `recv_multipart()` / equivalent multipart API.
- [ ] Obtain CONFIG from `tcp://<host>:5556` with `GET_CONFIG`.
- [ ] Validate `schema == vl53l8ch.cnh.v2`.
- [ ] Validate topic against `message_type`.
- [ ] Cache CONFIG by session and `config_id`.
- [ ] Decode binary parts using `metadata.parts` names, not fixed indexes.
- [ ] Respect little-endian dtypes.
- [ ] Validate payload byte size before reshape.
- [ ] Use C-order array reshaping.
- [ ] Treat `targets_per_zone` as dynamic.
- [ ] Treat optional motion data as optional.
- [ ] Treat `cnh_raw_block` length as dynamic.
- [ ] Convert CNH using `raw * 2**(-scaler)` when floating values are needed.
- [ ] Preserve raw CNH integer/scaler arrays for archival data when practical.
- [ ] Detect `sequence` gaps.
- [ ] Handle 8-bit `stream_count` wrap.
- [ ] Detect publisher restart/session change.
- [ ] Refetch CONFIG after restart or unknown `config_id`.
- [ ] Keep receive path nonblocking/fast enough for the application's loss tolerance.
- [ ] Do not interpret raw C blobs as portable structures without the matching ULD/ABI.
- [ ] Tolerate unknown future JSON keys and optional named parts when possible.

---

# 29. Source-of-truth hierarchy

When there is a conflict between assumptions in client software and actual received metadata, use this order of authority:

1. **V2 FRAME/CONFIG JSON metadata for the received message**
2. **The JSON `parts` descriptors for dtype, shape, and index**
3. **The V2 publisher source matching the deployed binary**
4. **The ST ULD source/header matching `uld_revision`**
5. Application assumptions/defaults

For raw ST blobs, the matching ST ULD version is essential.

The V2 implementation documented here was written against:

```text
VL53LMZ_API_REVISION = "VL53LMZ_2.0.16"
```

---

# 30. Summary

A correct V2 client should think of the protocol as:

```text
                   +-----------------------+
                   |  REP :5556            |
                   |  GET_CONFIG           |
                   |      -> CONFIG        |
                   +-----------+-----------+
                               |
                               v
                      cache configuration
                               |
                               | config_id
                               v
+----------------------+   +--------------------------+
| SUB :5555            |   | FRAME                    |
| /V2/CONFIG ----------+-->| JSON + named binary data |
| /V2/FRAME  ----------+-->| sequence + stream_count  |
+----------------------+   +--------------------------+
```

The most important implementation rules are:

1. **Receive each ZeroMQ multipart message as a unit.**
2. **Get CONFIG explicitly at startup instead of assuming the initial PUB CONFIG was received.**
3. **Decode binary parts by the JSON `name` descriptors.**
4. **Validate dtype, shape, and byte length before use.**
5. **Use `config_id` to associate frames with configuration.**
6. **Use `sequence` and `stream_count` to detect delivery and sensor-stream discontinuities.**
7. **Treat PUB/SUB as a low-latency best-effort stream, not guaranteed archival transport.**
8. **Preserve the raw CNH and calibration information when building archival recorders.**

