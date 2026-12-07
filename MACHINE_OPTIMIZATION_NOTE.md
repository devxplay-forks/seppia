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
>   - **Out-of-Git Launchers, QCache & Logs:** `D:\workspace\github\devxplay-forks\seppia-data\{configs,qcache,logs}\`

---

## 1. Target Models (`0.0.0.0:8081`, one active at a time)

Both engines (`seppia` and `Strata`) share the exact same model weights, port (`0.0.0.0:8081`), generic client API key convention (`sk-local-llm`), and unified model IDs (`<provider>-<model full name>-<quant>-<variant>`). Stop any running `:8081` server (`Ctrl+C`) before launching another.

1. **`sc117-qwen4-35b-a3b-iq4_xs-max`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-max.bat`)
   - **Weights:** `trunk40-UD-IQ4_XS.gguf` + `--ple-path Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` (host `mmap`) + `--drafter dflash2 --drafter-path dflash2\` (`RadixArk/Qwen4-35B-A3B-Dflash2`) + `--vision mmproj-BF16.gguf` (CUDA INT8).
   - **Flags:** `--quant kv=seal2,vision=int8 --embed-host --kv-grow on --ctx 1048576 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id sc117-qwen4-35b-a3b-iq4_xs-max --host 0.0.0.0 --port 8081`.
2. **`nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat`)
   - **Weights:** `Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf` + `--drafter dflash2 --drafter-path dflash2\` (`incoai/Inkling-2-Mini-DFlash2`) + `--vision inkling-2-mini-vision.safetensors` (extracted losslessly from `Inkling-2-Mini-Vision.strata`, BF16 -> CUDA INT8; Inkling vision kernels support `int8`/`fp8`/`bf16`).
   - **Flags:** `--quant kv=seal2,dense=int8,vision=int8 --kv-grow on --ctx 1048576 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound --host 0.0.0.0 --port 8081`.

---

## 2. Daily Launch Commands

```powershell
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-max.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat
```

- **Note on `--vision` near `900K–1M` KV fill:** `--kv-grow on` grows `seal2` KV lazily so `0–700K` contexts leave VRAM headroom for CUDA INT8 vision (`~480 MiB` host weights + encode scratch). Near `900K–1M` physical KV fill (`~23 GiB`), pass `--vision off` or `--ctx 524288` if an image request OOMs.
- **Note on Thinking Models (`enable_thinking`):** `seppia` returns `<think>` tokens in OpenAI `message.reasoning_content`. Pass `"enable_thinking": false` in `/v1/chat/completions` when direct `content` output is needed under tight `max_tokens`.

---

## 3. Traps & Boundaries (When to Use `Strata` Instead)

- **No `--vram-budget` gaming tiers on `32 GB` RAM:** `seppia` pins `~20.5 GiB` spilled experts in host RAM, colliding with 32 GB DDR4 + games. Use `Strata` (`sc117-qwen4-35b-a3b-iq4_xs-mid` / `-min`) when gaming.
- **OpenAI `/v1/chat/completions` only:** `seppia` does not serve Anthropic `/v1/messages` and does not validate bearer keys (`--api-key` does not exist; any header is accepted). Use `Strata` for `/v1/messages` clients.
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

1. **`CMakeLists.txt`:** Added `/Zc:preprocessor` to `CUDA` `-Xcompiler=...` flags (required by CUDA 13.5 CCCL).
2. **`src/kernels/dense/gemv.cu`:** Replaced outer-lambda `k_m` capture inside nested `with_fmt` generic lambdas with `using Km = decltype(mc)` (`Km::value`) for MSVC 19.44.
3. **`src/kernels/moe/wgemm.cu`:** Extracted `launch_wgemm_fp8_case` and `launch_wgemm_int8_case` helpers out of nested generic lambdas to eliminate an MSVC `msc1.cpp` C1001 ICE.
4. **`src/models/inkling2/weights.cpp`:** Added `is_rewrite_gguf_` support (`blk.0.attn_sink_proj.weight` detection) for Strata/Unsloth `is_rewrite_layout` GGUFs (`Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf`, handling `attn_rel_bias.weight` transpose, full-layer `attn_{k,v}_conv.weight` lag-reverse transpose, and `blk.*.loop_msg_query.weight`).
5. **`src/kernels/dense/mix.cu`:** Renamed local `k_cl` -> `k_router_cl = 32` in `launch_mix_router_m` so MSVC does not resolve `dim3(k_cl)` inside `dispatch_ns` to `detail::k_cl` (`16`).
6. **`src/cli/args.cpp`:** Passing `--vision PATH` now also sets `opt.overrides.has_vision = true` so `rtx_4090` / `rtx_3090` presets do not keep `has_vision = false` for Inkling.

---

## 5. Verification Log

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
