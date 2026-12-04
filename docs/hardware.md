# Hardware

## The reference machine

| | |
|---|---|
| Machine | Mac Studio (2026, `Mac17,14`) |
| Chip | Apple M5 Max |
| CPU | 18 cores: 6 super + 12 performance |
| GPU | 40 cores |
| Memory | 64 GB unified |
| Storage | 1 TB internal SSD |
| OS | macOS 27.0 |

Supporting pieces, both optional:

- **Cloud overflow:** a small Linux VPS running OmniRoute (an OpenAI-compatible multi-provider router),
  reached over Tailscale. Any OpenAI-compatible endpoint can stand in.
- **Repo share:** this repo lives on a NAS share that the Mac and the laptops mount at the same path,
  so `deploy.py` can be run from any of them (`WANDAVISION_HOST`). A plain clone on the Mac works too.

## Software versions it was tested with

| Component | Version |
|---|---|
| LiteLLM | 1.110.0 |
| llama-swap | v260 |
| mtplx | 2.13.2 |
| Splash | 1.7.6 |
| Caddy | 2.11.4 |
| Python (system) | 3.9.6 |

## Tiers and memory

The example tier scripts in `mtplx/bin/`:

| Tier | Model | Runtime | Weights | Cache cap | Context | Vision |
|---|---|---|---|---|---|---|
| fable | none: cloud only (`local = no`, answered by its `cloud` model) | — | — | — | — | — |
| opus | Qwen4-35B-A3B (MoE, 3B active), Q4_K_M GGUF (`lmstudio-community/Qwen4-35B-A3B-GGUF`) | Splash (RadixArk DFlash2 draft) | 36 GB file, of which ~11.5 GB (the PLE n-gram table) stays on disk; `--ple-memory 2G` caches its rows | `--max-memory 34G` | 200k input (262k window) | no |
| sonnet | Qwen3.6-35B-A3B (MoE, 3B active), UD-Q3_K_S GGUF (`unsloth/Qwen3.6-35B-A3B-GGUF`) | Splash (incoai DFlash2 draft) | ~15 GB | `--max-memory 18G` (bounds the KV) | 40k input (73,713-token window) | no |
| haiku | Qwen3.5-4B, MTPLX Optimized-Speed (`Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed`) | mtplx (MTP) | ~2.6 GB | 3 GB session bank | 262k | no |

On the reference Mac, opus runs resident with sonnet and haiku (34 GB + 18 GB caps + haiku):
`resident = (opus | judge) & sonnet & haiku`. On the reference Mac an abliterated build of the same opus
model scored 23/24 on `litellm/bench.py` at a median 247 tok/s (29 s cold load), and an IQ3_M build of the
sonnet model 23/24 at a median 191 tok/s (20 s cold load).

Long contexts cost memory fast. Measured on the reference Mac with the previous opus model (a dense 4-bit
Qwen3.8-27B) on TensorFold, whose KV is about twice Splash's (64 KiB/token against 32 KiB/token):

| Opus context | Decode | Peak memory |
|---|---|---|
| 128k | 41 tok/s | 47 GB |
| 200k | 28 tok/s | 52 GB |
| 250k | 19 tok/s | swaps |

The memory guard in `ultron_admit` sends new conversations to the cloud before that point.

## Measured speed

The 27B (opus tier), 4-bit, same client, thinking off, temperature 0.6, median of 3 runs (tok/s):

| Runtime | code | html | prose | file edit |
|---|---|---|---|---|
| mtplx, mixed-precision MTPLX pack, MTP depth 3 | 67.7 | 67.5 | 40.7 | 178.7 |
| **TensorFold, uniform 4-bit (`tier-opus-tensorfold.sh`)** | **153.5** | **142.2** | **67.0** | **494.6** |

TensorFold's output is byte-identical to serial decoding; its speedup comes from draft trees. Haiku
(mtplx, MTP, the Qwen3.5-4B pack above) runs ~226 tok/s end to end on a 2k-token code answer, with
parallel tool calls.

Run `cd litellm && uvx --with pyyaml python3 suite.py baseline --tool` to measure your own.

## Ready-made settings by RAM

The numbers that matter are weights + cache caps per tier, plus ~8–12 GB for macOS and everything
else. Each row names a model per tier and the `resident =` line for the `[routing]` section of
`tiers.conf`. That line uses llama-swap's matrix syntax: `&` = loaded together, `|` = one or the other,
parentheses group. When a request would need a load that doesn't fit the line, the admission hook
(`ultron_admit`) sends a new conversation to cloud overflow instead of making llama-swap swap (route
mode `local-only` swaps instead).

| Unified memory | opus | sonnet | haiku | `resident =` |
|---|---|---|---|---|---|
| 16–24 GB | Qwen3.5-9B MTPLX (~8.7 GB) | Qwen3.5-4B MTPLX (~2.6 GB) | Qwen3.5-2B GGUF on llama-server (`unsloth/Qwen3.5-2B-GGUF:Q4_K_M`, ~1.3 GB) | `opus \| (sonnet & haiku)` |
| 32 GB | Qwen3.5-9B MTPLX (~8.7 GB) | Qwen3.5-4B MTPLX (~2.6 GB) | Qwen3.5-2B GGUF on llama-server (~1.3 GB) | `opus & sonnet & haiku` |
| 48 GB | Qwen3.6-35B-A3B MTPLX (~21 GB) | Qwen3.5-9B MTPLX (~8.7 GB) | Qwen3.5-4B MTPLX (~2.6 GB) | `(opus \| sonnet) & haiku` |
| 64 GB | Qwen3.8-27B 4-bit on Splash (~16 GB + draft, `tier-opus-qwen38.sh`) | Swift 1.5 27B GGUF on Splash (~10.4 GB, `tier-sonnet-swift.sh`, `context = 110000`) | Qwen3.5-4B MTPLX | `(opus \| judge) & sonnet & haiku` |
| 96–128 GB | Qwen4-35B-A3B Q4_K_M on Splash (the example) | Qwen3.6-35B-A3B UD-Q3_K_S on Splash (the example) | Qwen3.5-4B MTPLX | `(opus \| judge) & sonnet & haiku` |

Fable is a cloud-only tier in every row (`local = no`): it takes no memory, so it never appears in
`resident =`. Below 64 GB, delete the `[judge]` section from `tiers.conf` and give the smaller rows
their own scripts (the 9B and 35B scripts are `tier-sonnet-mtplx.sh` and `tier-opus-qwen36.sh`: copy
one over `tier-sonnet.sh` / `tier-opus.sh` and follow its header for the `tiers.conf` keys). The example `[sonnet]`
loads on demand and unloads after 10 minutes unused (`ttl = 600`, `preload = no`); on 64 GB and up you
can keep it and haiku loaded instead (`ttl = 0`, `preload = yes`), and the image judge (~5.7 GB, optional) takes the big tier's slot:
`(opus | judge) & sonnet & haiku`. Per row, beyond the models:

- **16–24 GB:** opus alone, or the two small tiers together. Session-bank caps 2–3 GB, context 64k–128k.
  The 9B pack has a vision tower, so that tier gets `vision = yes`. Send heavy work to the cloud.
- **32 GB:** the same models, all resident (~13 GB of weights). Caps 3–4 GB each. The 27B's Metal budget (`--max-memory 34G` in `tier-opus.sh`) does not fit a 32 GB Mac next to the other tiers, so the 35B-A3B or 9B packs stand in for opus here.
- **48 GB:** opus and sonnet take turns next to an always-loaded haiku. In `tier-opus.sh` lower the
  session bank (`MTPLX_SESSION_BANK_MAX_BYTES=3G`) and the context (add `--context-window 131072`, and
  set `context` in `tiers.conf`).
- **64 GB:** the example scripts as they are.
- **128 GB:** raise opus's memory budget (`--max-memory` in `tier-opus.sh`, and `--max-cache-disk`) so long
  conversations stay cached.

Runtimes other than mtplx and Splash: `mtplx/bin/examples/` has llama-server and mlx_lm.server
tier scripts. To change a tier, edit its script (`MODEL`, flags) and its keys in `tiers.conf` (`vision`,
`context`, …); see [configuration.md](configuration.md#swapping-a-model). Intel Macs and other operating
systems are not supported: mtplx, Splash and mlx-lm are MLX-based, and the service layer is launchd.
