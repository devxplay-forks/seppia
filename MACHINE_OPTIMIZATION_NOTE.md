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
>   - **Shared Weights:** `D:\workspace\github\devxplay-forks\llm_models\unsloth-qwen4-iq4_xs\` (official baseline + shared PLE/vision/dflash2 sidecars), `D:\workspace\github\devxplay-forks\llm_models\sc117-qwen4-iq4_xs\` (uncensored trunk overlay), and `M:\llm_models\inkling-2-mini-unbound\` (junctioned at `D:\workspace\github\devxplay-forks\llm_models\inkling-2-mini-unbound\`)
>   - **Out-of-Git Launchers, QCache, KV Parking & Logs:** `D:\workspace\github\devxplay-forks\seppia-data\{configs,qcache,kv,logs}\`

---

## 1. Target Models (`0.0.0.0:8081`, one active at a time)

Both engines (`seppia` and `Strata`) share the exact same model weights, port (`0.0.0.0:8081`), generic client API key convention (`sk-local-llm`), and unified model IDs (`<provider>-<model full name>-<quant>-<variant>`). Stop any running `:8081` server (`Ctrl+C`) before launching another.

1. **`{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-mid`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-mid.bat` — **Primary daily manual work**)
   - **Weights:** `{unsloth,sc117}-qwen4-iq4_xs\trunk40-UD-IQ4_XS.gguf` + shared `unsloth-qwen4-iq4_xs\` sidecars (`--ple-path Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` `10.73 GiB` PLE UVA pinned, `--drafter dflash2 --drafter-path dflash2\`, `--vision mmproj-BF16.gguf` CUDA INT8).
   - **Flags:** `--quant kv=seal4,vision=int8 --embed-host --kv-grow on --ctx 524288 --kv-host-budget 3gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id {unsloth,sc117}-qwen4-35b-a3b-iq4_xs-mid --host 0.0.0.0 --port 8081 --api-key sk-local-llm --top-k 20 --top-p 0.95 --hud`.
2. **`{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-max`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-max.bat` — **Giant-file reading**)
   - **Weights:** Same per-provider trunk (`{unsloth,sc117}-qwen4-iq4_xs\trunk40-UD-IQ4_XS.gguf`) + shared `unsloth-qwen4-iq4_xs\` sidecars.
   - **Flags:** `--quant kv=seal2,vision=int8 --embed-host --kv-grow on --ctx 1048576 --kv-host-budget 3gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id {unsloth,sc117}-qwen4-35b-a3b-iq4_xs-max --host 0.0.0.0 --port 8081 --api-key sk-local-llm --top-k 20 --top-p 0.95 --hud`.
3. **`{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-min`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-min.bat` — **Multi-worker sessions**)
   - **Weights:** Same per-provider trunk (`{unsloth,sc117}-qwen4-iq4_xs\trunk40-UD-IQ4_XS.gguf`) + shared `unsloth-qwen4-iq4_xs\` sidecars.
   - **Flags:** `--quant kv=fp8,vision=int8 --embed-host --kv-grow on --ctx 262144 --kv-host-budget 3gb --kv-disk D:\workspace\github\devxplay-forks\seppia-data\kv --max-queue 16 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id {unsloth,sc117}-qwen4-35b-a3b-iq4_xs-min --host 0.0.0.0 --port 8081 --api-key sk-local-llm --top-k 20 --top-p 0.95 --hud`.
4. **`nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound`** (`D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat`)
   - **Weights:** `Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf` + `--drafter dflash2 --drafter-path dflash2\` (`incoai/Inkling-2-Mini-DFlash2`) + `--vision inkling-2-mini-vision.safetensors` (extracted losslessly from `Inkling-2-Mini-Vision.strata`, BF16 -> CUDA INT8; Inkling vision kernels support `int8`/`fp8`/`bf16`).
   - **Flags:** `--quant kv=seal2,dense=int8,vision=int8 --kv-grow on --ctx 1048576 --qcache-dir D:\workspace\github\devxplay-forks\seppia-data\qcache --model-id nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound --host 0.0.0.0 --port 8081 --api-key sk-local-llm --hud`.

---

## 2. Daily Launch Commands

```powershell
D:\workspace\github\devxplay-forks\seppia-data\configs\run-unsloth-qwen4-35b-a3b-iq4_xs-mid.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-unsloth-qwen4-35b-a3b-iq4_xs-max.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-unsloth-qwen4-35b-a3b-iq4_xs-min.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-mid.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-max.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-sc117-qwen4-35b-a3b-iq4_xs-min.bat
D:\workspace\github\devxplay-forks\seppia-data\configs\run-nokeepai-inkling-2-mini-26.4b-a3.4b-q4_k_m-unbound.bat
```

- **Qwen4 Variant Selection (`dense=int8`, `--drafter dflash2`, `--kv-host-budget 3gb`, `--kv-disk`, `--max-queue 16`, `--top-k 20 --top-p 0.95`):**
  - **`mid` (`512K`, `kv=seal4`):** Recommended daily manual default. Fits 100% of `512K` (`160/2,980 MiB` KV under `--kv-grow on`, surviving `504,110`-token needle + `1720x1720` vision with `0` warnings), delivers `496.4 tok/s` `short+code` (`-0.52%` vs `seal2`'s `499.0 tok/s`), and improves KV fidelity `4.4x` (`mean_kl 0.001062` vs `0.004645`).
  - **`max` (`1M`, `kv=seal2`):** Reserved for giant-file reading; `--kv-grow on` leaves vision headroom across `0–700K` contexts (near `900K–1M` physical KV fill `~23 GiB`, pass `--vision off` or switch to `mid` if an image request OOMs).
  - **`min` (`256K`, `kv=fp8`):** Optimized for parallel worker queues; `8-bit` KV (`2,640 MiB` max under `--kv-grow on`) avoids 4-bit Viterbi overhead for `14.8–15.0K tok/s` prefill and `629.9 tok/s` decode at `224K`.
- **Note on Thinking Models (`enable_thinking`):** `seppia` returns `<think>` tokens in OpenAI `message.reasoning_content`. Pass `"enable_thinking": false` in `/v1/chat/completions` when direct `content` output is needed under tight `max_tokens`.
- **Post-Rebase Runtime Behavior (`upstream/main` `1bcdfc1`):**
  - `--drafter hybrid` on Qwen4 engages zero-VRAM wide suffix verify (`T=24..127` AIMD) when `temperature <= 0` and no sampling penalties (`presence_penalty`/`frequency_penalty`/`repeat_penalty`) are active (`src/models/qwen4/qwen4_spec.cpp:307`). The fork threshold patch (`match_len >= 16, min = 16, init = 24` in `src/models/common/suffix.h`) removes medium-hit slowdowns on non-code `short` tasks (`437.9 -> 480.5 tok/s` on `min`); note that on Windows WDDM + host-spilled MoE experts, eager wide verify (`~38.2 ms/rnd`) breaks even vs CUDA-graphed `DFlash2` (`~7.08 ms/rnd`) only above `~36+ tok/rnd` (`dflash2` still leads pure `HumanEval` and mixed `32 tok/rnd` copy edits at `861–937 tok/s`).
  - `seppia serve` loads GGUF `general.sampling.*` metadata (`#88`, `src/cli/sampling_defaults.cpp`): `Inkling-2` embeds `general.sampling.top_k = 50` (kept active by omitting `--top-k` to prevent `--top-k 0` tail-sampling JSON/Unicode corruption), while all 6 Qwen4 launchers enforce `--top-k 20 --top-p 0.95` server fallbacks (overridable per request, leaving `--temperature` / `--presence-penalty` unset).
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
3. **`src/models/common/suffix.h` & `tests/cpu/draft_suffix.cpp`:** Raised `#75` wide-suffix entry gate (`k_suffix_wide_min_match_len = 16`, `k_suffix_aimd_min_tokens = 16`, `k_suffix_aimd_init_tokens = 24`) in `lookup_wide_suffix` while preserving `SuffixWideMatch::is_strong()` (`>= 7`/`>= 8`) for CUDA-graphed `M <= 8` `HybridDFlash2`.

*(Absorbed upstream on rebase to `1bcdfc1`: `CMakeLists.txt` `/Zc:preprocessor` in `#74`, `src/kernels/dense/gemv.cu` in `#73`, `src/kernels/dense/mix.cu` `k_router_cl` in `#87`, and `src/cli/args.cpp` `--vision` override in `#82`.)*

---

## 5. Verification Log

### 2026-12-11 (Post-Rebase `d2157ba` / `8bc18c3` Rebuild, Pin-Budget Fix, Fork A/B & Highest-KV Execution)

- **Stage 0 (Build, CPU Suite, Lint, Spills & Pin-Budget Root Cause):**
  - Built `build\sm89\seppia.exe` (`2026-12-11 11:46`, `121,231,360` bytes) via VS 2022 `cl` + `CUDA 13.5` (`--preset sm89`).
  - `ctest --test-dir build/sm89 --output-on-failure -L cpu`: **`39/39` passed** (`11.95s`); `python3 scripts/perf_lint.py --strict`: **`0` violations**; `scripts/check_spills.py --strict-hot` across all `51` non-test `.cu.obj` (`7,612` `sm_89` entries): **`0` fork spills** (`2` pre-existing upstream `pruned_unembed.cu` `verify_finalize_kernel` `STACK=8 STL=1 LDL=1` entries).
  - **Root cause found on unchanged `.bat` launchers:** `#107` pins `10.73 GiB` PLE (`qwen4: PLE UVA pinned`), so `--kv-host-budget 4gb` overflows Windows' `16.0 GiB` pin cap (`os::host_pin_limit_bytes()`) and fails boot (`tier::HostRam: failed to allocate 4294967296 bytes within RAM budget`) on `min`, `mid`, and `max`. `--kv-host-budget auto` also emits `host_pin_pageable` + `tier_host_disabled` warnings. **`--kv-host-budget 3gb`** boots cleanly across all 3 tiers with **`0` `[seppia:perf:warn]`** and preserves HostRam + NVMe KV parking.
  - **Stage 0 `bench_v3` Baselines (`--suite short,code --limit 10 --runs 1`, `dflash2`, `--kv-host-budget 3gb`):**
    - `min` (`fp8`, `256K`): **`523.0 tok/s`** (`3.80 tok/verify`, TTFT `45.9 / 72.3 ms`), `HumanEval` **`882.3 tok/s`** (`6.64`), `math` **`801.9 tok/s`**, `0` warnings.
    - `mid` (`seal2`, `512K`): **`499.0 tok/s`** (`3.32 tok/verify`, TTFT `45.2 / 76.1 ms`), `HumanEval` **`865.9 tok/s`** (`6.43`), `240K` needle (`288,507` tok -> `COBALT-5760-240K`, `24.126s` prefill, `0.450s` decode, `0` warnings).
    - `max` (`seal2`, `1M`): **`498.6 tok/s`** (`3.32 tok/verify`, TTFT `46.1 / 75.4 ms`), `HumanEval` **`866.1 tok/s`** (`6.43`), `0` warnings.
- **Stage 1 (`suffix.h` & Drafter A/B on `Qwen4 min`, `256K`, `kv=fp8`):**
  - `--drafter dflash2`: **`523.0 tok/s`** `short+code` (`882.3` HumanEval, `801.9` math) and **`2.643s` (`945.9 tok/s`, `6.38/rnd`)** on `160`-line copy-edit (`6248 -> 2500` tok).
  - `--drafter hybrid` (fork `suffix.h` `16/16/24`): `516.9 tok/s` `short+code` (`928.6` HumanEval), `4.516s` (`553.6 tok/s`, `11.37/rnd`) copy-edit.
  - `--drafter hybrid` (upstream `suffix.h` `8/16`): `517.1 tok/s` `short+code` (`+0.04%`, `< +3%` gate; `929.3` HumanEval), `4.487s` (`557.2 tok/s`, `11.37/rnd`) copy-edit.
  - `--verify-path --tie-margin 0.25` (`gen_prompts.json`): identical `6` non-argmax, `2/437` (`0.45%`) above `0.25` (`max_gap=0.8750`) across all 3 arms.
  - **Decision:** Keep `--drafter dflash2` (`+69.8%` faster on copy-edit, faster `short+code`) and keep `src/models/common/suffix.h` at fork `16/16/24`.
- **Stage 2 (Highest-Possible KV Ladder — Full-Context Fill + Vision + `bench_v3`):**
  - **`min` (`256K`):** `bf16` (`340/5200 MiB`, `525.9 tok/s` short) **OOM'd at `252K`** (`CUDA_ERROR_OUT_OF_MEMORY`); **`fp8`** (`180/2640 MiB`) passed **`252,283` tok** (`17.945s`, `ok=True`), `ocr_320x80` (`'INKLING 42'`, `0.76s`), and `big_1720x1720` (`2,955` tok, `0.63s`, `0` warnings). **Winner: `kv=fp8`.**
  - **`mid` (`512K`):** `fp8` (`5280 MiB`) & `k8v4` (`5280 MiB`) **OOM'd at `504K`**; **`seal4`** (`160/2980 MiB`), `seal3` (`120/2340`), and `seal2` (`120/1700`) all passed **`504,110` tok** (`seal4`: `47.631s` prefill, `269.5 tok/s` decode, `ok=True`). `bench_v3` `short+code`: `seal4` **`496.4 tok/s`** (`-0.52%` vs `seal2` `499.0`, within `<5%` gate) vs `seal3` `498.0 tok/s`. `seal4` also passed `ocr_320x80` (`'INKLING 42'`, `0.61s`) and `big_1720x1720` (`2,955` tok, `0.61s`, `0` warnings). **Winner: `kv=seal4` (`4.4x` lower KL than `seal2`).**
  - **`max` (`1M`):** `seal3` (`120/4680 MiB`) **OOM'd at `954K`**; **`seal2`** (`120/3400 MiB`) passed **`954,679` tok** (`107.048s` prefill, `258.4 tok/s` decode, `ok=True`), `ocr_320x80` (`0.68s`), and `big_1720x1720` (`0.66s`, `0` warnings). **Winner: `kv=seal2`.**
  - **`Inkling-2` (`1M`):** `seal3` **OOM'd at `838K`**; **`seal2`** passed **`838,372` tok** (`469.851s` prefill, `0.720s` decode, `'COBALT-8720-940K'`), `ocr_320x80` (`0.60s`), and `big_1720x1720` (`0.52s`, `0` warnings). **Winner: `kv=seal2`.**
- **Stage 3 (`Inkling-2` `#88` Sampling & Promoted Launcher Changes):**
  - Omitting `--top-k` (honoring GGUF `general.sampling.top_k = 50`) yielded clean tool calls, `primes` `[101, 103, 107, 109, 113]` on first try, `accept=2.68/rnd`, and `0` warnings; `--top-k 0` emitted corrupted tool JSON (`\u6b49`/`\u0646` Unicode garbage) and misclassified `111` as prime before self-correcting. **Decision:** Keep `Inkling-2` `.bat` untouched (no `--top-k 0`).
  - **Updated `..\seppia-data\configs\run-{unsloth,sc117}-qwen4-35b-a3b-iq4_xs-{min,mid,max}.bat`:** Promoted `--kv-host-budget 3gb` on all 6 Qwen4 launchers and upgraded `mid` (`unsloth` + `sc117`) from `kv=seal2` -> **`kv=seal4`**.

### 2026-12-09 (Same-Build `dflash2` vs `hybrid` A/B Matrix & Executed Launcher Re-Config)

- **6-Way `bench_v3` A/B (`build\sm89\seppia.exe`, `--suite short,code --limit 10 --runs 1`):**
  - `min` (`fp8`, `256K`): `dflash2` **`498.6`** (`3.41`) `short+code` / **`862.3`** (`6.61`) `HumanEval` / **`737.7`** `math` vs `hybrid` `481.0` (`3.48`) / `712.8` (`10.06`) / `706.4` (`45.1 ms` TTFT).
  - `mid` (`seal3`, `512K`): `dflash2` **`487.0`** (`3.36`) `short+code` / **`847.9`** (`6.52`) `HumanEval` / **`734.1`** `math` vs `hybrid` `471.0` (`3.44`) / `694.7` (`9.79`) / `716.7` (`44.8 ms` TTFT).
  - `max` (`seal2`, `1M`): `dflash2` **`482.2`** (`3.32`) `short+code` / **`844.3`** (`6.51`) `HumanEval` / **`734.3`** `math` vs `hybrid` `472.4` (`3.44`) / `696.1` (`9.79`) / `716.0` (`45.3 ms` TTFT).
- **External Synthesis (`lcz.me` & `sfumato-ai/seppia`):** `lcz.me` (`topic/3597`, `3604`, `3686`, `3611`, `3646`) confirms `--drafter dflash2 --quant kv=seal2 --embed-host` is the universal optimal 24 GB setup; upstream `#86` confirms post-`#75` `--drafter hybrid` code regression; PR `#88` + `lcz.me/topic/3727` motivate `--top-k 20 --top-p 0.95` fallback defaults.
- **Executed Launcher Update & Verification (`../seppia-data/configs/*.bat`):**
  - Updated `run-sc117-qwen4-35b-a3b-iq4_xs-{min,mid,max}.bat` to `--drafter dflash2`, upgraded `mid` to `kv=seal2`, added `--top-k 20 --top-p 0.95` before `--hud`, kept `suffix.h` (`16/16/24`) as safety floor, and left `Inkling-2` untouched.
  - Boot-smoked all 3 `.bat` launchers live on `:8081` (`min` `180/2640 MiB` `fp8`, `mid` `120/1700 MiB` `seal2`, `max` `120/3400 MiB` `seal2`): `decode_graph=ON spec_graph=ON l2_hints=ON`, `0` `[seppia:perf:warn]`, and `HTTP 200` on `/v1/models` & `/v1/chat/completions`.
  - `mid` (`kv=seal2`, `--drafter dflash2`) verified `0/354` `--verify-path --tie-margin 0.25` (`max_gap=0.25`), `240K` needle recall (`255,073` tok -> `"COBALT-0000-240K"`, `17.922s` prefill = `14.2K tok/s`, `411.8 tok/s` decode, `0` warnings), omitted-sampling fallback (`HTTP 200`), and deterministic `"temperature": 0.0` override (`"391"` == `"391"`).
  - `ctest --test-dir build\sm89 --output-on-failure -L cpu` (`37/37`, `9.05s`) + `python3 scripts/perf_lint.py --strict` (`0` violations) verified clean.

### 2026-12-09 (Fork Wide-Suffix Threshold Patch — `suffix.h` `16/16/24`)

- **TDD, Build & Lint:** `tests/cpu/draft_suffix.cpp` (`test_suffix_aimd`) verified RED (`16 != 24`) -> GREEN after `src/models/common/suffix.h` update; `cmake --build --preset sm89 -j` + `ctest --test-dir build\sm89 --output-on-failure -L cpu` passed `37/37` (`9.08s`); `python3 scripts/perf_lint.py --strict` passed (`0` violations).
- **`bench_v3` `short,code` (`--limit 10 --runs 1`, `--drafter hybrid`):**
  - `min` (`fp8`, `256K`): `all short+code` recovered **`437.9 -> 480.5 tok/s`** (`+42.6 tok/s`, `3.48 tok/verify`, TTFT `45.8 / 71.8 ms`); `HumanEval code` `718.1 tok/s` (`10.06 tok/verify`).
  - `mid` (`seal3`, `512K`): `all short+code` recovered **`427.8 -> 470.8 tok/s`** (`+43.0 tok/s`, `3.44 tok/verify`, TTFT `47.5 / 74.8 ms`); `HumanEval code` `693.5 tok/s` (`9.79 tok/verify`).
- **`160`-Line Verbatim Copy-Edit A/B (`5,761` prompt tok, `2,500` gen tok, `temperature=0`, `min` `kv=fp8`):**
  - `--drafter hybrid`: `accept=31.88/rnd`, `2.995s` decode (`834.7 tok/s`, `570.9 eff tok/s`), `0` warnings.
  - `--drafter dflash2`: `accept=6.64/rnd`, `2.667s` decode (**`937.4 tok/s`**, `689.3 eff tok/s`), `0` warnings — establishing the RTX 4090 WDDM eager wide-verify break-even at `~36+ tok/rnd` (`~38.2 ms/rnd` eager vs `~7.08 ms/rnd` graphed `DFlash2`).
- **`--verify-path` Invariance (`gen_prompts.json`, `--effort low`, `--tie-margin 0.25`):** `min` `0/279` (`max_gap=0.25`), `mid` `0/354` (`max_gap=0.25`), `max` `0/354` (`max_gap=0.25`), `0` `[seppia:perf:warn]`.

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
