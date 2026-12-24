# Security Policy

## Supported Versions

Security fixes are applied to the latest minor release on the `main` branch.

| Version | Supported |
| :--- | :--- |
| `0.5.x` | Yes |
| `< 0.5.0` | No |

## Runtime Privacy & Network Behavior

- All inference executes locally in-process. `lect` never transmits input text, telemetry, or usage metadata over the network.
- Network access occurs only when a Python caller invokes `lect download` or initializes `Detector` with `auto_download=True` (default) and no verified local bundle is present.
- Official model downloads only accept `http`/`https` URLs, enforce exact `ModelSpec.size_bytes` caps during streaming, verify the pinned SHA-256 digest before moving the file into place, and write via unique temporary files.

## Offline & Integrity-Pinned Deployment

For environments that disallow runtime network access or ambient cache usage:

1. Provision the `.lect` bundle ahead of time (`lect download` or from Hugging Face / GitHub Releases) into a trusted read-only location.
2. Load with explicit path, `auto_download=False`, and an explicit SHA-256 digest:

```python
from lect import Detector

det = Detector(
    "/opt/models/lect_v05.lect",
    auto_download=False,
    expected_sha256="10972a2f88e88028b185cf18412e164a3695885dbd11813b114f80f70ec1d0a7",
)
```

`resolve_model_path()` does not inspect the current working directory (`./models/`). `Detector` verifies `expected_sha256` (and pinned official bundle digests) over the exact same file handle / memory mapping used to load the weights inside Rust (`Detector::from_file_verified`), eliminating check-then-load TOCTOU races.

## Build Provenance & Native Loader Guarantees

- Prebuilt Python wheels (`cp310-abi3`), source distributions, and the pure-Rust `lect` crate are built and published from GitHub Actions ([`.github/workflows/release.yml`](.github/workflows/release.yml)) using OIDC Trusted Publishing for both PyPI and crates.io.
- Native `.lect` bundle loading in `crates/lect` validates magic bytes, header JSON, class/label/dimension invariants, tensor alignment, EOF bounds, and exact tensor element counts before executing inference.

## Reporting a Vulnerability

Please report suspected security issues (such as memory-safety bugs when parsing crafted `.lect` bundles, path/download handling flaws, or supply-chain concerns) privately via [GitHub Security Advisories](https://github.com/LiJiaHua1024/lect/security/advisories/new).

If private advisories are unavailable, email `minecraft_benli@163.com` with reproduction steps and affected versions. Please avoid opening public issues for undisclosed vulnerabilities.
