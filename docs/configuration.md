# Configuration

Three kinds of settings, kept apart on purpose:

| Kind | Where | Changed by | Takes effect |
|---|---|---|---|
| Deploy-time | `wandavision.conf` in the repo (git-ignored) | you | next `./deploy.py push` |
| Secrets and runtime | `~/.litellm/env` on the Mac | you | LiteLLM restart (`./deploy.py push litellm` or `launchctl kickstart -k gui/$(id -u)/com.litellm.proxy`) |
| Live switches | `~/.ultron/*-mode` files | the Wanda panel (or `echo`) | next request, no restart |

## wandavision.conf

| Key | Default | What |
|---|---|---|
| `WANDAVISION_HOSTNAME` | `localhost` | fills `__HOSTNAME__` in `caddy/Caddyfile`: the HTTPS site name |
| `WANDAVISION_HOST` | empty | ssh host to deploy to; empty = this machine |
| `WANDAVISION_REMOTE_ROOT` | this repo's path | where the repo lives on `WANDAVISION_HOST` |
| `GPU_BOX_HOSTNAME` | `localhost` | `gpu-box/deploy.py` only: fills `__HOSTNAME__` in `gpu-box/caddy/Caddyfile`, the GPU box's HTTPS site name |

Environment variables with the same names override the file. `__HOME__` is always your home
directory. `./deploy.py render DIR` writes the filled-in files to `DIR` so you can review them.

## ~/.litellm/env

Template: [`litellm/env.example`](../litellm/env.example).

| Key | What |
|---|---|
| `LITELLM_MASTER_KEY` | the API key clients send; required |
| `LITELLM_PORT` | default 4000 |
| `OMNIROUTE_BASE`, `OMNIROUTE_KEY` | cloud overflow endpoint (`…/v1`) and key; also used by the media hook and Wanda |
| `ULTRON_MEDIA_PUBLIC` | public base URL for generated media (`https://your-mac…/media`) |
| `ULTRON_ADMIT_MODE`, `LOOP_BREAKER_MODE`, `ULTRON_MEDIA_MODE`, `ULTRON_RESCUE_MODE` | fallbacks when the mode files are missing |
| `ULTRON_MEM_LOW_GB`, `ULTRON_SWAPOUT_MB_S` | memory guard thresholds; 0 turns a check off |
| `ULTRON_MEM_CLEAR_GB` | once tripped, the memory guard holds until headroom is back over this (5) |
| `ULTRON_PRESSURE_TRIP` | kernel pressure level that trips the memory guard: 4 = critical (default), 2 = warn |
| `ULTRON_CHAT_BRIDGE` | `on` (default): `/v1/messages` to the cloud endpoint go through LiteLLM's chat-completions bridge; `off`: LiteLLM's `/v1/responses` bridge |
| `ULTRON_MEM_WAIT_S` | memory gate: how long a local-only request waits for other tiers to finish (300; 0 = off) |
| `FIRECRAWL_API_KEY`, `CONTEXT7_API_KEY` | optional keys for the `search/` service (`POST /ultron/search`); re-read per request, empty = lower rate limit |
| `ULTRON_HINDSIGHT_URL`, `ULTRON_HINDSIGHT_BANK` | Hindsight memory server and bank (empty URL = the hook does nothing) |
| `ULTRON_HEADROOM_MODEL_LIMIT` | largest tier input cap, for Headroom compression (200000) |
| `ULTRON_COMFY_URL`, `ULTRON_COMFY_WORKFLOWS` | media hook tries this ComfyUI first for image generation/edit (empty = off); workflow folder (`~/.ultron/comfy`) |
| `ULTRON_DECISIONS_MODEL`, `DECISIONS_API_KEY` | model filled in for a Decisions API pass-through body that names none (empty), and its key |
| `ULTRON_REFUSED_HOLD_S`, `ULTRON_SHED_LOST_TOKENS`, `ULTRON_BACKLOG_GB` | admission sends a tier to cloud for this long after the server refused for memory (300), after a cache shed lost this many tokens (8192), or while disk saves are backed up past this many GB (2; 0 = off) |

## Live switches

| File | Values | Default | What |
|---|---|---|---|
| `~/.ultron/route-mode` | `auto`, `local-only`, `cloud-only` | `auto` | where new conversations may go |
| `~/.ultron/route-mode-<tier>` | `auto`, `local-only`, `cloud-only` | `auto` | per-tier override of `route-mode` (the buttons on each Wanda tier card); `auto` follows the global switch, and `ultron/<tier>` ids ignore a tier's `cloud-only` |
| `~/.ultron/admit-mode` | `enforce`, `shadow`, `off` | `shadow` | admission rewrites the model (`enforce`) or only logs (`shadow`) |
| `~/.ultron/loop-breaker-mode` | `enforce`, `shadow`, `off` | `enforce` | loop breaker acts or only logs |
| `~/.ultron/media-mode` | `enforce`, `shadow`, `off` | `shadow` | media prompts go to OmniRoute or only log |
| `~/.ultron/rescue-mode` | `enforce`, `shadow`, `off` | `enforce` | a tool call written as a ```bash block becomes a real tool call, or only logs |
| `~/.ultron/trace-mode` | `on`, `off` | `off` | save each local-tier agent conversation's latest request to `~/.ultron/traces/` (for `lora/`) |
| `~/.ultron/headroom-mode` | `on`, `off` | `off` | compress every chat request in-process with Headroom (needs `pip install headroom-ai` in LiteLLM's environment) |
| `~/.ultron/hindsight-mode` | `on`, `off` | `off` | recall and retain notes in a Hindsight memory server (`ULTRON_HINDSIGHT_URL`) |

Wanda's Controls & routing section has a switch for each; the trace tap's is in its LoRA section.

Start with admission and media in `shadow`, watch the ADMIT and MEDIA tabs in Wanda for a day, then
switch to `enforce`.

## Per-request overrides

| Header / metadata | Effect |
|---|---|
| `x-route: cloud` | this conversation goes to `cloud/<tier>` |
| `x-route: private` | never leaves the Mac |
| `x-loop-breaker: off` or metadata `{"loop_breaker": "off"}` | skip the loop breaker |
| `x-media: off` | skip the media hook |

Every response carries `x-ultron-route` with the decision and its reason.

## Model names

| Requested model | Tier |
|---|---|
| `ultron/fable`, `claude-fable-*`, `fable` | fable (cloud only: `local = no`, answered by its `cloud` model) |
| `ultron/opus`, `claude-opus-*`, `opus` | opus |
| `ultron/sonnet`, `claude-sonnet-*`, `claude-*` (anything else Claude), `sonnet` | sonnet |
| `ultron/haiku`, `claude-haiku-*`, `haiku` | haiku |
| `ultron/judge`, `judge` | the image judge (`routed = no`: only by name, never a fallback for other ids) |
| `cloud/<tier>` for each tier with `cloud =` | straight to the cloud overflow model |
| `media/image`, `media/image-edit`, `media/embed` | OmniRoute image, edit, embedding endpoints |

`/v1/models` lists the `ultron/*`, `cloud/*` and `media/*` ids and one current Claude id per tier;
the wildcards and bare names route but aren't listed. All of it comes from the `match` and `advertise`
keys in `litellm/tiers.conf`; the table shows the example tiers.

## Swapping a model

Tier names never change, so clients and LiteLLM don't either.

1. Edit `MODEL` (and sampling flags if the model card says so) in `mtplx/bin/tier-<name>.sh`.
2. In `litellm/tiers.conf`, update that tier's `context`, `vision`, `think_in_content` and
   `chat_only` to what the new model and runtime support (the script's header lists them).
3. If memory changes, recheck `resident` in `tiers.conf` and the cache caps in the script.
4. `./deploy.py push`, then unload the tier from Wanda so the next request loads the new model.
5. A tier's other keys (`effort`, `reasoning_effort`, `reasoning_content`, `effort_cap`, `max_output_tokens`, `check_endpoint`) are documented in the `tiers.conf` header.
6. `cd litellm && uvx --with pyyaml python3 suite.py` to validate routing and vision.

## Adding a tier or a hook

- **A new deployed file:** put it in the matching folder and add it to `COMPONENTS` in `deploy.py`.
- **A hook:** write it as a LiteLLM `CustomLogger` with a `proxy_handler_instance`, add it under
  `litellm_settings.callbacks` in `config.yaml` (order matters), add a test, and list it in
  `COMPONENTS`. If it needs a live switch, add an entry to `MODES` in `wanda/server.py`.
- **A tier:** add a `[section]` to `litellm/tiers.conf` (its keys are documented at the top of the
  file), give it a script `mtplx/bin/tier-<name>.sh`, add it to `resident`, and `./deploy.py push`.
  deploy.py builds the llama-swap and LiteLLM entries from `tiers.conf`; the hooks and Wanda read it
  directly. Other runtimes: [`mtplx/bin/examples/`](../mtplx/bin/examples/README.md).
- **A helper model that isn't a tier** (like the image judge): the same, plus `routed = no` in its
  section. Clients reach it only as `ultron/<name>`; it never takes a conversation, has no cloud
  overflow, and any tier may unload it. Give it a slot in `resident` the way `[judge]` shares the big
  tier's: `(opus | judge) & sonnet & haiku`.

## Running without a cloud provider

Leave `OMNIROUTE_BASE` empty in `~/.litellm/env`, and set route mode to `local-only` and media mode
to `off`. The `cloud/*` and `media/*` entries stay in `config.yaml` but nothing routes to them; Wanda
shows the cloud panels as "not configured". When a
tier can't load, llama-swap swaps (evicting another tier) instead of overflowing.
