# WeatherNext Local

[![CPU checks](https://github.com/gustavorubim/weathernext-local/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/gustavorubim/weathernext-local/actions/workflows/ci.yml)

Run the official **WeatherNext 2 Mini** research checkpoint on a single NVIDIA
GPU and explore its precipitation forecast on an interactive world map. The
same dashboard can catalog authorized **Global MetNet** nowcast outputs without
misrepresenting imported data as locally generated inference.

This repository is deliberately exact about what is and is not executable:

| Capability | Local status | Resolution / cadence | Notes |
|---|---:|---:|---|
| WeatherNext 2 full model | Not supported on this GPU | 0.25° / 6 h | The official repository requires H100-class memory. |
| `WeatherNextCyclones_Mini_<2024` | Verified: 1 step / 1 member | 1.0° / 6 h | Official WN2/FGN-family checkpoint; the conservative path completed on this RTX 4070. |
| Global MetNet | Blocked on upstream artifacts | ~0.05° / 15 min, 12 h | Google has published the system and paper, but not executable source code or weights. |
| Authorized Global MetNet output | Import and visualize | Preserved from source | Recorded as an import, never as a local model run. |

The full model and Mini constraints come from the pinned
[Google DeepMind WeatherNext v0.3.0 repository](https://github.com/google-deepmind/weathernext/tree/v0.3.0).
Global MetNet capability comes from its
[official paper](https://arxiv.org/abs/2510.13050). This is research software,
not an official weather forecast, alert, or warning.

## Why WSL2

This computer has an RTX 4070 with 12,282 MiB VRAM, 96 GB system RAM, and a
current NVIDIA driver. JAX CUDA execution is not supported by native Windows;
the model therefore runs in an isolated Ubuntu WSL2 distribution. The setup
does not modify or remove other registered WSL distributions.

The tested architecture is:

```mermaid
flowchart LR
    A["Official WN2 Mini weights + HRES sample"] --> B["JAX/CUDA inference in WSL2"]
    B --> D["Canonical run: forecast.nc + manifest.json"]
    C["Authorized Global MetNet NetCDF"] --> E["Strict importer + provenance"]
    E --> D
    D --> F["Dash/Leaflet precipitation map"]
```

## Quick start

Open PowerShell in this repository. The first command creates or reuses an
isolated WSL distribution named `WeatherNext`, installs Python 3.12 and a pinned
environment under `/opt/weathernext-local`, and verifies JAX:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
.\scripts\wnx.cmd doctor
```

On a computer where WSL2 is not already enabled, run the setup command from an
Administrator PowerShell. Windows may require a restart after enabling WSL;
restart and run the same setup command again. Existing WSL distributions are
not removed or modified unless they are the validated `WeatherNext` distro;
that named distro is deliberately reused and its `/opt/weathernext-local`
environment is updated.

Before creating a missing `WeatherNext` distro, setup verifies that the
installed WSL package reports its version and advertises the required
`wsl.exe --install` options (`--name`, `--location`, and `--vhd-size`). If that
preflight fails, open an Administrator PowerShell, run `wsl.exe --update`,
restart Windows if requested, and rerun setup. If WSL is not installed, first
run `wsl.exe --install --no-distribution`, restart, and then update WSL.

Provisioning runs as WSL root only long enough to install the verified toolchain
under `/opt`. Model, importer, test, and dashboard commands run as the dedicated
unprivileged `weathernext` user.

Download the official checkpoint plus the smallest official input sample. Both
files are checked against their published byte sizes and GCS MD5 values before
they are installed:

```powershell
.\scripts\wnx.cmd fetch --steps 1
```

Run the conservative RTX 4070 configuration:

```powershell
.\scripts\wnx.cmd run --steps 1 --members 1
```

Then launch the dashboard and open <http://127.0.0.1:8050>:

```powershell
.\scripts\wnx.cmd dashboard --port 8050
```

The dashboard binds to loopback by default and has no authentication layer.
Binding it to another interface therefore requires an explicit acknowledgement:

```powershell
.\scripts\wnx.cmd dashboard --host 0.0.0.0 --port 8050 `
  --confirm-network-exposure
```

Only use that option on a network you intend to expose the local run catalog
to. Debug mode is refused for every non-loopback bind.

The dashboard reads only completed run directories under `data/runs`. It does
not invent demonstration forecasts. Select the run, valid time, and ensemble
member to render precipitation with explicit source units and accumulation
intervals. If a WeatherNext output contains negative precipitation cells, the
map and its KPIs apply an explicit display-only floor at zero and show a warning
with the affected-cell count and raw minimum. `forecast.nc` remains unchanged,
and the clicked-point series retains the unfloored model values (after unit
conversion).

## Technical documentation

- [Execution contract, model boundaries, run format, tests and attribution](docs/technical-guide.md)
- [License](LICENSE) and [NOTICE](NOTICE)
- [Contributing](CONTRIBUTING.md) and [Security](SECURITY.md)

Local CI runs only synthetic, CPU-safe application and provenance tests. It does not install model extras, download forecasts/checkpoints, or establish GPU execution results.
