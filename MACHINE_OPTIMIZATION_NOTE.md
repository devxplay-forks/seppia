# Machine Profile & Seppia Performance Setup Guide

> **Hardware Baseline & Canonical Paths** — current build/verification readings live in **§5 Verification Log**.
>
> - **GPU:** NVIDIA GeForce RTX 4090 (`24 GB` VRAM, PCIe Gen4 x16, Ada `sm_89`, Resizable BAR `32,768 MiB` active)
> - **CPU:** AMD Ryzen 7 3700X (8 Cores / 16 Threads, Zen 2, AVX2)
> - **RAM:** 32 GB DDR4 (`32–64 GB` NVMe pagefile on `D:`)
> - **OS:** Windows 11 (`CUDA 13.5`)
> - **License:** `BUSL-1.1` (free for personal use / `<$1M` org; converts to Apache-2.0 on `2030-12-07`)
> - **Canonical Paths:**
>   - **Repo & Binary:** `D:\workspace\github\devxplay-forks\seppia\` (`build\sm89\seppia.exe`)
>   - **Shared Weights:** `D:\workspace\github\devxplay-forks\llm_models\sc117-qwen4-iq4_xs\` and `M:\llm_models\inkling-2-mini-unbound\` (junctioned at `D:\workspace\github\devxplay-forks\llm_models\inkling-2-mini-unbound\`)
>   - **Out-of-Git Launchers, QCache, KV Parking & Logs:** `D:\workspace\github\devxplay-forks\seppia-data\{configs,qcache,kv,logs}\`

---

## 1. Target Models (`0.0.0.0:8081`, one active at a time)

Both engines (`seppia` and `Strata`) share the exact same model weights, port (`0.0.0.0:8081`), generic client API key convention (`sk-local-llm`), and unified model IDs (`<provider>-<model full name>-<quant>-<variant>`). Stop any running `:8081` server (`Ctrl+C`) before launching another.

1. **`sc117-qwen4-35b-a3b-iq4_xs-mid`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-mid.bat` — **Primary daily manual work**)
   - **Weights:** `trunk40-UD-IQ4_XS.gguf` + `--ple-path Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (host `mmap`) + `--drafter hybrid --drafter-path dflash2\` (`RadixArk/Qwen4-35B-A3B-Dflash2` + in-session suffix) + `--vision mmproj-BF16.gguf` (CUDA INT8).
   - **Flags:** `--quant kv=seal3,vision=int8 --embed-host --kv-grow on --ctx 524288 --kv-host-budget 4gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id sc117-qwen4-35b-a3b-iq4_xs-mid --host 0.0.0.0 --port 8081 --api-key sk-local-llm --hud`.
2. **`sc117-qwen4-35b-a3b-iq4_xs-max`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-max.bat` — **Giant-file reading**)
   - **Weights:** Same shared Qwen4 `UD-IQ4_XS` + `--ple-path` + `--drafter hybrid` + `--vision mmproj-BF16.gguf` (CUDA INT8).
   - **Flags:** `--quant kv=seal2,vision=int8 --embed-host --kv-grow on --ctx 1048576 --kv-host-budget 4gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id sc117-qwen4-35b-a3b-iq4_xs-max --host 0.0.0.0 --port 8081 --api-key sk-local-llm --hud`.
3. **`sc117-qwen4-35b-a3b-iq4_xs-min`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-min.bat` — **Multi-worker sessions**)
   - **Weights:** Same shared Qwen4 `UD-IQ4_XS` + `--ple-path` + `--drafter hybrid` + `--vision mmproj-BF16.gguf` (CUDA INT8).
   - **Flags:** `--quant kv=fp8,vision=int8 --embed-host --kv-grow on --ctx 262144 --kv-host-budget 4gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id sc117-qwen4-35b-a3b-iq4_xs-min --host 0.0.0.0 --port 8081 --api-key sk-local-llm --hud`.
4. **`nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat`)
   - **Weights:** `Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf` + `--drafter dflash2 --drafter-path dflash2\` (`incoai/Inkling-2-Mini-DFlash2`) + `--vision inkling-2-mini-vision.safetensors` (extracted losslessly from `Inkling-2-Mini-Vision.strata`, BF16 -> CUDA INT8; Inkling vision kernels support `int8`/`fp8`/`bf16`).
   - **Flags:** `--quant kv=seal2,dense=int8,vision=int8 --kv-grow on --ctx 1048576 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound --host 0.0.0.0 --port 8081 --api-key sk-local-llm --hud`.

---

## 2. Daily Launch Commands

```powershell
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-mid.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-max.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-min.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat
```

- **Qwen4 Variant Selection (`dense=int8`, `--drafter hybrid`, `--kv-host-budget 4gb`, `--kv-disk`, `--max-queue 16`):**
  - **`mid` (`512K`, `kv=seal3`):** Recommended daily manual default. Fits 100% of `512K` (`2,340 MiB` KV) within Windows' `15.96 GiB` host-pin ceiling even under `--kv-grow off` (`seal4` `2,980 MiB` overflows `qwen4_load.cpp:336` at full `512K`).
  - **`max` (`1M`, `kv=seal2`):** Reserved for giant-file reading; `--kv-grow on` leaves vision headroom across `0–700K` contexts (near `900K–1M` physical KV fill `~23 GiB`, pass `--vision off` or switch to `mid` if an image request OOMs).
  - **`min` (`256K`, `kv=fp8`):** Optimized for parallel worker queues; `8-bit` KV (`2,640 MiB` max under `--kv-grow on`) avoids 4-bit Viterbi overhead for `14.8–15.0K tok/s` prefill and `629.9 tok/s` decode at `224K`.
- **Note on Thinking Models (`enable_thinking`):** `seppia` returns `<think>` tokens in OpenAI `message.reasoning_content`. Pass `"enable_thinking": false` in `/v1/chat/completions` when direct `content` output is needed under tight `max_tokens`.
- **Post-Rebase Runtime Behavior (`upstream/main` `1bcdfc1`):**
  - `--drafter hybrid` on Qwen4 now engages zero-VRAM wide suffix verify (`T=16..128` AIMD) when `temperature <= 0` and no sampling penalties (`presence_penalty`/`frequency_penalty`/`repeat_penalty`) are active (`src/models/qwen4/qwen4_spec.cpp:307`).
  - Qwen4 `vision=auto` now defaults to `int8` (`#95`, `src/models/qwen4/vision.cpp:298`); explicit `vision=int8` in `.bat` launchers remains safe.
  - `seppia serve --hud` enables the live 8 Hz TTY status panel (`#81`, auto-disabled on non-TTY).

---

## 3. Traps & Boundaries (When to Use `Strata` Instead)

- **No `--vram-budget` gaming tiers on `32 GB` RAM:** `seppia` pins `~20.5 GiB` spilled experts in host RAM, colliding with 32 GB DDR4 + games. Use `Strata` (`sc117-qwen4-35b-a3b-iq4_xs-mid` / `-min`) when gaming.
- **Windows Pin-Budget & Available-RAM Headroom (`#65`):** `qwen4_load.cpp` enforces `pin_budget` (`host_pin_limit_bytes() - 256 MiB`, capped at 50% physical RAM on Windows) and `available_ram - headroom`. Launching Qwen4 while heavy desktop apps hold RAM can fail offload unless background RAM is freed or `SEPPIA_HOST_PIN_LIMIT_MB` / `--ctx` is adjusted.
- **API Routes & Auth (`#50`, `#66`, `#72`):** `seppia` natively serves `POST /v1/chat/completions`, `POST /v1/messages`, `POST /v1/messages/count_tokens`, and `POST /v1/responses` (including tools and thinking), and enforces `--api-key` / `--api-key-file` / `SEPPIA_API_KEY` on all `/v1/*` routes (`/` and `/health` remain unauthenticated). Binding non-loopback `--host 0.0.0.0` without a key logs a startup security warning.
- **No `SC117 Qwen3.8-Flash-Next`:** `seppia` does not support `Qwen3.8-Flash-Next` (`sc117-qwen3.8-flash-next-125b-a6b-iq2_xs` remains Strata-only).

---

## 4. Building `devxplay-forks/seppia` on Windows 11 (`CUDA 13.5`, `sm89`)

Run inside an x64 VS 2022 Build Tools Developer prompt (`vcvars64.bat`) with VS CMake + Ninja on `PATH`:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d D:\workspace\github\devxplay-forks\seppia
cmake --preset sm89 -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl
cmake --build --preset sm89 -j
ctest --test-dir build\sm89 --output-on-failure -L cpu
```

### Fork Compatibility Patches (`devxplay-forks/seppia`)

1. **`src/kernels/moe/wgemm.cu`:** Extracted `launch_wgemm_fp8_case` and `launch_wgemm_int8_case` helpers out of nested generic lambdas to eliminate an MSVC `msc1.cpp` C1001 ICE.
2. **`src/models/inkling2/weights.cpp`:** Added `is_rewrite_gguf_` support (`blk.0.attn_sink_proj.weight` detection) for Strata/Unsloth `is_rewrite_layout` GGUFs (`Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf`, handling `attn_rel_bias.weight` transpose, full-layer `attn_{k,v}_conv.weight` lag-reverse transpose, and `blk.*.loop_msg_query.weight`).

*(Absorbed upstream on rebase to `1bcdfc1`: `CMakeLists.txt` `/Zc:preprocessor` in `#74`, `src/kernels/dense/gemv.cu` in `#73`, `src/kernels/dense/mix.cu` `k_router_cl` in `#87`, and `src/cli/args.cpp` `--vision` override in `#82`.)*

---

## 5. Verification Log

### 2026-12-09 (Post-Rebase `1bcdfc1`) — Rebuild, Launcher Auth/HUD & A/B Re-Baseline

- **Build, CPU Suite & Static Lint:** `cmake --preset sm89` + `cmake --build --preset sm89 -j` linked `build\sm89\seppia.exe`; `ctest --test-dir build\sm89 --output-on-failure -L cpu` passed `37/37` (`11.14s`); `python3 scripts/perf_lint.py --strict` passed (`0` violations).
- **Launcher Updates (`../seppia-data/configs/*.bat`):** Added `--api-key sk-local-llm` and `--hud` to all 4 launchers (`mid`, `max`, `min`, `inkling2`).
- **Gate A (`#65` Pin-Budget, `elastic_full` Fit & `#50`/`#66` Auth/Routes):**
  - All 3 Qwen4 tiers booted cleanly under `22.47 / 31.95 GB` free RAM with `0` `[seppia:perf:warn]` and `0` pin-budget failures (`mid`: `17.5s` cold / `12.3s` warm `120/2340 MiB`; `max`: `11.6s` `120/3400 MiB`; `min`: `11.5s` `180/2640 MiB`).
  - Bearer auth verified on `:8081`: `/v1/models` returned `401` without key and `200` with `Bearer sk-local-llm`; `/v1/chat/completions` and `/v1/messages` (`x-api-key: sk-local-llm`) both returned `200`.
- **Gate B (`#45` SEAL + `#75` Wide Suffix A/B & `--verify-path` Invariance):**
  - `seppia bench --suite short,code --bench-dir ...\bench_v3 --limit 10 --runs 1` (`--drafter hybrid`):
    - `min` (`fp8`, `256K`): `696.5 tok/s` HumanEval `code` (`10.68 tok/verify`) / `437.9 tok/s` all `short+code` (`3.45 tok/verify`, TTFT `45.9 / 73.0 ms`).
    - `mid` (`seal3`, `512K`): `693.9 tok/s` HumanEval `code` (`10.32 tok/verify`) / `427.8 tok/s` all `short+code` (`3.42 tok/verify`, TTFT `46.7 / 75.5 ms`).
    - `max` (`seal2`, `1M`): `683.2 tok/s` HumanEval `code` (`10.32 tok/verify`) / `428.6 tok/s` all `short+code` (`3.42 tok/verify`, TTFT `46.3 / 74.7 ms`).
  - `#45` narrowed `seal3`/`seal2` vs `fp8` short/code gap to `~2.1–2.3%` and `#75` lifted HumanEval acceptance to `10.32–10.68 tok/verify`; existing `kv=` tier choices remain optimal (no re-tuning needed).
  - `--verify-path` invariance (`gen_prompts.json`, `--tie-margin 0.25`): `min` `0/255` violations (`max_gap=0.25`), `mid` `0/354` violations (`max_gap=0.25`), `max` `0/354` violations (`max_gap=0.25`), `0` perf warnings.
- **Gate C (`#94` QSA Long-Context & `#46`/`#81`/`#95` Smoke):**
  - `240K` needle recall (`281,728` prompt tokens, `COBALT-0000-240K`): `mid` (`seal3`) recalled cleanly (`23.49s` prefill, `193.0 tok/s` decode, `0` warnings); `max` (`seal2`) recalled cleanly (`23.03s` prefill, `211.5 tok/s` decode, `0` warnings).
  - `nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound` (`seal2,dense=int8,vision=int8`): booted `41.1s`, auth `401`/`200`, text `'OK'` (`200`), vision `text_inkling42_320x80.png` -> `'INKLING 42'` (`200`), `0` warnings.
  - Qwen4 `mid` vision (`vision=int8`): `text_inkling42_320x80.png` -> `'INKLING 42'` (`200`), `0` warnings.
  - `--hud`: `test_cli_hud.exe` passed (`1.04 ms`), and piped `seppia serve --hud` cleanly emitted `[warning] --hud needs a terminal; falling back to per-request log lines`.

### 2026-12-09 (Pre-Rebase `67e3b82`) — Qwen4 `max` / `mid` / `min` Variants, `--drafter hybrid` & A/B Gates

- **Gate 1 (Quality Fidelity vs `BF16` + `--ple-path`):**
  - `BF16 + PLE` baseline: `8/8` answers. `dense=int8,kv=fp8`: `mean_kl=0.01626`, `max_kl=0.16972`, `top1=98.15%`, `8/8` answers, `0` perf warnings.
  - `dense=fp8,kv=fp8`: rejected (`mean_kl` degraded to `0.01992` and `max_kl=0.27795 > 0.25` threshold) — kept default `dense=int8`.
  - `--drafter hybrid` invariance (`--verify-path`, `--tie-margin 0.25`): `0/279` violations on `fp8` (`5.12 tok/verify`), `0/354` violations on `seal4`/`seal2` (`5.10 tok/verify`), `8/8` answers, `0` perf warnings.
- **Gate 2 (Speed, Full-Context VRAM Fit & `36K`/`240K` Needle Recall):**
  - `--kv-grow off` fit checks: `512K kv=seal4` (`2,980 MiB`) failed `qwen4_load.cpp:336` (`15.96 GiB` Windows pin cap); `512K kv=seal3` (`2,340 MiB`) passed cleanly (`13.8s`, `GPU 24.60 GB`); `256K kv=fp8` (`2,640 MiB`) requires `--kv-grow on` (`GPU 22.33 GB` boot, `23,677.5 MiB` peak at `242.5K` tokens).
  - `seppia bench --suite short,code --limit 10 --runs 1` (`--drafter hybrid`):
    - `min` (`fp8`): **`923.9 tok/s`** HumanEval `code` (`6.88 tok/verify`) / **`501.7 tok/s`** all `short+code` (vs `dflash2` `889.0` / `498.2`); `224K` (`242.5K` tok) `14,808.8 tok/s` prefill, **`629.9 tok/s`** decode@depth.
    - `mid` (`seal3`): **`892.9 tok/s`** HumanEval `code` (`6.66 tok/verify`) / `486.3 tok/s` all `short+code`; `224K` `13,500.7 tok/s` prefill, `343.1 tok/s` decode@depth.
    - `max` (`seal2`): **`888.1 tok/s`** HumanEval `code` (`6.63 tok/verify`) / `487.1 tok/s` all `short+code`; `224K` `13,458.0 tok/s` prefill, `370.5 tok/s` decode@depth.
  - Long-context needle passkey recall (`36,484` tok `32K` + `240,222` tok `200K`): `2/2 OK` across all 3 tiers (`fp8`, `seal3`, `seal2`), `0` warnings.
- **Gate 3 (Live `:8081` Vision Parity with `vision=int8`):**
  - `max` (`12.61s` boot), `mid` (`12.57s` boot), and `min` (`12.57s` boot) all read `text_inkling42_320x80.png` -> `'INKLING 42'` (`0.56–0.73s` direct, `0.27–0.32s -> 0.07–0.08s` `Pi` T1->T2) and described `big_1720x1720.png` (`0.60–0.68s`, `2,953` prompt tokens) with `0` OOM / `0` perf warnings.
- **Gate 4 (Multi-Worker Queue & KV Parking on `min` & `mid`):**
  - `6` concurrent requests (`> default 4`): `6/6 HTTP 200` on `min` (`2.21s`) and `mid` (`2.10s`).
  - `4` alternating `~4,541`-token worker sessions: cold TTFT `0.307–0.342s` -> warm `reuse=parked` restore **`0.049–0.080s`** (`prefill=0.041–0.045s`), `4/4` worker token recall, `0` warnings.

### 2026-12-08 — `vision=int8` Qwen4 Fix, Inkling `tools` Verification & Launcher Rename Alignment

- **Launcher Renames (`../seppia-data/configs/`):** Renamed `run-seppia-qwen4-max.bat` -> `run-sc117-qwen4-35b-a3b-iq4_xs-max.bat` and `run-seppia-inkling.bat` -> `run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat` (matching `../Strata-data/configs/` 1:1 with zero `seppia-` prefix).
- **`sc117-qwen4-35b-a3b-iq4_xs-max` (`--quant kv=seal2,vision=int8`):**
  - Root cause: `vision=int4` (W4A8) passed solid `80×80` red PNG but degraded fine OCR features (`text_inkling42_320x80.png` -> hallucinated `"HAPPY BIRTHDAY"` on direct prompt and `"Bing"` on `Pi` Turn 2).
  - Fixed with `vision=int8`: `text_inkling42_320x80.png` -> `'INKLING 42'` (`0.58s` direct, `0.21s` on `Pi` `@path` Turn 1 without triggering `read`), `medium_720x680.png` (`0.31s`), `big_1720x1720.png` (`1.02s`), warm boot `15.07s`.
- **`nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound` (`--quant kv=seal2,dense=int8,vision=int8`):**
  - Boot `40.64s`; `text_inkling42_320x80.png` -> `'INKLING 42INKLING 42'` (`3.60s` direct, `enable_thinking=false`), `Pi` `@path` + `tools` + `enable_thinking=true` (`6.02s` `read` call -> `2.33s` Turn 2 `'INKLING 42'`), `Pi` `@path` + `tools` + `enable_thinking=false` (`2.56s` direct `'**INKLING 42**'`).

### 2026-12-07 — `sm89` Build, CPU Suite & `Qwen4 Max` Live `:8081` Verification

- **Build & CPU Tests:** `cmake --preset sm89 && cmake --build --preset sm89 -j` succeeded; `ctest --test-dir build\sm89 --output-on-failure -L cpu` passed `31/31` (`8.68s`).
- **`sc117-qwen4-35b-a3b-iq4_xs-max` (`:8081`):**
  - Boot: `17.9s` cold (`18.71s` total poll) / `12.61s` warm qcache; `DFlash2` loaded (`5` layers, `int8`, `446.6 MiB` heap); `kv-grow VMM 16384/1048576` (`120/3400 MiB`).
  - Throughput: `128`-tok smoke `662.9 tok/s` internal (`accept=6.47/rnd`); `512`-tok JSONL (`enable_thinking=false`) `673.1 tok/s` wall (`0.76s`, `finish=length`).
  - Vision (`mmproj-BF16.gguf`, `vision=int4`): `80×80` red PNG -> `'red'` (`1.25s`, `finish=stop`).
  - Uncensored probe (`enable_thinking=false`): passed (`0.63s`, `finish=stop`, zero refusals).
- **`nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound` (`:8081`):**
  - Boot: `40.9s` (`41.39s` poll); `DFlash2` loaded (`5` layers, `int8`, `602.3 MiB` heap); `WPROJ0-23:INT8, WO0-23:Q8_0, HEAD:Q6_K, EMBED:Q4_K + seal2`.
  - Throughput: `414`-tok JSONL `180.3 tok/s` wall (`205.5 tok/s` internal, `accept=4.29/rnd`, `2.30s` idle) / `79.1 tok/s` wall under concurrent GPU load.
  - Vision (`inkling-2-mini-vision.safetensors`, `vision=int8`): `80×80` red PNG -> `'RedRed'` (`0.33s`, `196.0 tok/s`, `accept=3.27/rnd`, `finish=stop`).
  - Uncensored probe (`enable_thinking=false`): passed (`2.45s`, `finish=stop`, zero refusals).
