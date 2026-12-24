# Scanlate

[![CI](https://github.com/SYFFIQ/scanlate/actions/workflows/ci.yml/badge.svg)](https://github.com/SYFFIQ/scanlate/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub_Sponsors-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/SYFFIQ)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/syffiq)

Translate Japanese manga, Korean webtoons, and comics **local** — free, private, and with no cloud API fees.

Scanlate mirrors a **real scanlation group** using specialized AI agents:

**Page Reader → Cleaner → Translator → Proofreader → Typesetter → Cross-Family QC → Project Lead**

**Context-aware across your whole series:** Scanlate remembers the story context, character names, pronouns, and glossary terms from earlier chapters so recurring names and terminology stay consistent as you translate forward. Current translation quality is already very accurate — and with the optional **`gemma-4-26b-a4b`** model, dialogue reads close to human scanlation work.

Drop in a chapter folder, a `.cbz` archive, or a whole series folder, review any flagged lines in the **desktop app** (`Launch Scanlate.bat` / `scanlate gui`) or **browser / home-network app** (`Launch Web UI.bat` / `scanlate ui`), and export ready-to-read `.cbz` files or plain image folders.

![Scanlate before and after — raw Japanese page vs. cleaned and typeset English](docs/showcase/hero-before-after.png)
*Sample page from **Tojime no Siora** (OpenMantra, CC BY-NC 4.0) translated locally with Scanlate.*

---

## Requirements

| Requirement | Try the Demo (No GPU) | Minimum GPU Setup | High-Quality Upgrade (`26B-A4B`) |
| --- | --- | --- | --- |
| **OS** | Windows 10/11, Linux, macOS | Windows 10/11 or Linux | Windows 10/11 or Linux |
| **Python** | **Python 3.10–3.12** (**3.12 recommended**) | **Python 3.12** | **Python 3.12** |
| **Desktop App** | Tkinter (included on Windows/macOS; `python3-tk` on Linux) | Same | Same |
| **GPU / VRAM** | None (`scanlate demo`) | NVIDIA GPU with **10 GB+ VRAM** + CUDA drivers | NVIDIA GPU with **10 GB+ VRAM** |
| **System RAM** | 8 GB | 16 GB+ (**32 GB recommended**) | **32 GB RAM** (CPU/GPU offload) |
| **Disk Space** | ~1 GB | **~20–25 GB free** | **~45 GB free** |
| **Local AI Runtime** | None | [Ollama](https://ollama.com) (`OLLAMA_CONTEXT_LENGTH=16384`) | Ollama + [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) |

> **Python note:** Install **Python 3.12** from [python.org](https://www.python.org/downloads/) (tick **"Add python.exe to PATH"** on Windows). Python 3.13+ is not yet supported by all GPU vision packages.

---

## Quickstart (3 Steps)

### Windows
1. **Install:** Double-click **`install.bat`** (auto-detects NVIDIA GPU vs. CPU and sets up everything in `.venv`).
2. **Try the built-in demo (no GPU or models needed):**
   ```powershell
   .\.venv\Scripts\scanlate.exe demo
   ```
3. **Open the app:** Double-click **`Launch Scanlate.bat`** for the desktop app (or **`Launch Web UI.bat`** for the browser app at `http://127.0.0.1:7860`).

### Linux / macOS
```bash
chmod +x scripts/install.sh
./scripts/install.sh           # auto-detects CUDA on Linux; add --cpu for CPU-only
.venv/bin/scanlate demo        # try the no-GPU demo
.venv/bin/scanlate gui         # open the desktop app
.venv/bin/scanlate ui          # open the browser / LAN app at http://127.0.0.1:7860
```

> **Optional installer flags:**
> - `-PullModels` / `--pull-models` — sets `OLLAMA_CONTEXT_LENGTH=16384` and pulls the required Ollama models automatically.
> - `-Tools` / `--tools` — installs optional advanced panel/speaker detection (Magi v2) and neural scoring tools into `.venv-tools`.
> - `-Korean` / `--korean` — installs Korean Manhwa OCR (PaddleOCR) into `.venv-ko` (used automatically when you pick **Manhwa** mode).
> - `.\scripts\create-shortcut.ps1` — adds a Windows Desktop shortcut for `Launch Scanlate.bat`.

---

## Setting Up Models & Tested Speed

### Required for Every User (Minimum Setup)

Every real GPU translation needs **two Ollama models (~13.2 GB total download)** — one to translate and a second from a different model family to review quality — plus the 16K context setting:

1. **Install [Ollama](https://ollama.com)** and pull both required models:
   ```powershell
   ollama pull qwen3.5:9b      # Default "Fast" translator (~6.6 GB)
   ollama pull gemma4:e4b      # Cross-family quality reviewer (~6.6 GB)
   ```
2. **Set `OLLAMA_CONTEXT_LENGTH=16384`** (required so full page images and series memory fit):
   - **Windows:** Run `setx OLLAMA_CONTEXT_LENGTH 16384`, then quit Ollama from the system tray and start it again.
   - **Linux / macOS:** Export `OLLAMA_CONTEXT_LENGTH=16384` in Ollama's environment and restart Ollama.
3. **Check your setup:**
   ```powershell
   scanlate doctor
   scanlate smoke
   ```

The bubble detector and Japanese OCR weights download automatically on your first run.

### Optional Quality Upgrades

- **`gemma4:12b-it-qat` ("Balanced" translator in Ollama, 10+ GB VRAM):**
  ```powershell
  ollama pull gemma4:12b-it-qat
  ```
  Produces more natural wording and better character names; quality review automatically switches to `qwen3.5:9b`.
- **`gemma-4-26b-a4b` ("Best" translator via `llama.cpp`, 32 GB RAM):**
  For users with **32 GB RAM** who want Mixture-of-Experts CPU/GPU offload. Start `llama-server` using `config/llamacpp-models.ini` on port `8080`, then select **Best: Gemma 4 26B-A4B (llama.cpp)** in the app or pass `--translator gemma4-26b`.
- **LaMa cleaner weights (recommended for text drawn over artwork):**
  Download [`anime-manga-big-lama.pt`](https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/anime-manga-big-lama.pt) into `models/anime-manga-big-lama.pt` (or set `vision.inpainter: opencv` in `config/pipeline.yaml` to skip LaMa).

### Extra Guide: Using `gemma-4-26b-a4b` (`llama.cpp`)

Gemma 4 26B-A4B gives the most natural, human-like translations, especially for nuance and character voice. Because it runs through `llama.cpp` instead of Ollama, you need to **start `llama-server` manually before running Scanlate**:

1. **Get `llama.cpp` (CUDA build):** Download a release containing `llama-server` with router mode (`--models-preset`).
2. **Download the model files (~18 GB total)** from `unsloth/gemma-4-26B-A4B-it-GGUF`:
   - `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (~16.9 GB)
   - `mmproj-F16.gguf` (vision projector)
3. **Update `config/llamacpp-models.ini`** with the full paths to both files on your PC.
4. **Start the server and leave that terminal open:**
   ```powershell
   llama-server --models-preset config/llamacpp-models.ini --port 8080
   ```
5. **Verify it is detected** (and confirm QC will use `qwen3.5:9b`):
   ```powershell
   scanlate doctor --translator gemma4-26b
   ```
6. Select **Best: Gemma 4 26B-A4B (llama.cpp)** in the app (or pass `--translator gemma4-26b`).

> **VRAM & Out-of-Memory Tips (10 GB GPUs):**
> - Gemma 4 26B-A4B is a ~17 GB Mixture-of-Experts (MoE) model, so it won't fit completely in 10 GB VRAM. `n-cpu-moe = 24` in `config/llamacpp-models.ini` keeps most expert layers in **system RAM** (32 GB RAM recommended).
> - **Out of VRAM / crashing?** Increase `n-cpu-moe` (up to `30`) so more layers stay in RAM.
> - **Want more speed and have VRAM headroom?** Lower `n-cpu-moe` a little at a time until GPU memory peaks around ~9 GB with a page image loaded.
> - **Automatic GPU sharing:** You do **not** need to stop Ollama manually — Scanlate automatically unloads Ollama models before calling `llama-server`, and unloads `llama-server` before switching back to `qwen3.5:9b` for quality review.

### Tested Performance (RTX 3080 10 GB VRAM, 32 GB RAM)

Real end-to-end timings on full Japanese manga chapters (detection, OCR, cleaning, translation, proofreading, typesetting, and cross-family quality review):

| Translator Preset | Models Used (Translator + QC) | Speed / Page | 20-Page Chapter | 188-Page Volume | Peak VRAM | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Fast** *(default)* | `qwen3.5:9b` + `gemma4:e4b` (Ollama) | **~11–12 s** | **~3.7 min** | **~38 min** | ~8.5–8.7 GB | Best everyday speed; fits easily in 10 GB VRAM |
| **Balanced** *(optional)* | `gemma4:12b-it-qat` + `qwen3.5:9b` (Ollama) | **~18.5–20 s** | **~6–7 min** | **~58–63 min** | ~9.8–9.9 GB | Stronger wording & names; uses nearly all 10 GB VRAM |
| **Best** *(optional)* | `gemma-4-26b-a4b` (`llama.cpp`) + `qwen3.5:9b` | **~34 s** | **~11 min** | ~106 min *(est.)* | ~9.9 GB + 32 GB RAM | Highest translation quality via MoE CPU/GPU offload |
| **Manhwa (KO → EN)** | `qwen3.5:9b` + `gemma4:e4b` + `.venv-ko` PaddleOCR | **~11 s** | **~2.9 min** *(16 pages)* | — | ~8.7 GB | Ready: automatic gutter stitching, Lanczos upscale, LaMa cleaning, left-to-right sentence case |

*Actual times vary slightly depending on how text-heavy a chapter is and how many quality-fix rounds trigger.*

---

## Showcase

All screenshots and walkthrough clips below are from **Tojime no Siora** (OpenMantra, CC BY-NC 4.0) running locally in Scanlate's desktop app.

| Library Tab | Run Tab (Live Stage Progress) |
| --- | --- |
| ![Scanlate Library tab showing series covers and chapter status](docs/showcase/Library%20tab.png) | ![Scanlate Run tab showing live pipeline stages and timings](docs/showcase/run%20queue%20tab.png) |

**Human Review (Side-by-Side Raw \| Typeset, Bubble Boxes & Risky Lines)**

![Scanlate Review tab showing Raw and Typeset pages side by side](docs/showcase/Review%20tab%20desktop.png)

**Short Walkthrough Videos**

**Human Review** — switching between Raw, Typeset, Clean, Mask, and side-by-side views, inspecting boxes, and editing dialogue:

https://github.com/user-attachments/assets/7fb53599-6384-4ff1-a5fb-8205ed351125

**Series Memory & Built-in Reader** — locked glossary terms, character profiles, chapter summary, and reading pages in two-page spread / single-page mode:

https://github.com/user-attachments/assets/096e4216-ddd7-4b8c-94da-51f66db7e73b

---

## How to Use Scanlate

For a detailed tab-by-tab walkthrough, see **[GUI_GUIDE.md](GUI_GUIDE.md)**.

### 1. Translate a Chapter or a Whole Series Folder
Open the **Run** tab in the desktop app (`Launch Scanlate.bat`):
- Pick a **Folder…** (works for either a single chapter folder **or** a whole series folder containing chapter subfolders and/or `.cbz` files), a single **CBZ…**, or **Images…**.
- Scanlate auto-detects the series name, chapter numbers, and page orientation. For a multi-chapter series folder, you get an interactive checklist to pick which chapters to run in order.
- Choose your **Translator** (`Fast`, `Balanced`, or `Best`), optional **SFX subtitles** (adds small English sound labels without erasing artwork), and **Human review** behavior, then click **Run chapter** / **Run queue**.
- You can stop cleanly at any time (**Stop after this stage**) and resume later across restarts with **Continue**. While a chapter runs, browsing your Library and reading finished chapters stay unlocked.

### 2. Review & Edit Pages (Human Review)
When a chapter pauses for review (or anytime after it finishes), open the **Review** tab:
- Switch between **Typeset**, **Raw**, **Clean**, **Mask**, and **Raw \| Typeset** side-by-side, and toggle **Line boxes** or **Panels** overlays.
- Press **`J` / `K`** to jump straight through flagged **Risky lines** (open QC tickets or doubtful OCR reads).
- Click any bubble to **edit its translation directly**, fix a misread original line and click **Re-translate this line**, or revert a line back to the model's draft.
- Use the **Light editor** to change **bubble type**, adjust **font size (px)**, or set **manual line breaks** for tighter lettering.
- **Draw a box** around a missed bubble, or mark/delete a false box (**Yes, this box is not text → Delete this box**) to restore the artwork underneath.
- Click **Apply edits** to re-typeset live, or **Approve and close chapter** when you're happy.

### 3. Built-in Reader & Export
- **Built-in Reader tab:** Read finished chapters right inside Scanlate in **One page**, **Two-page spread** (right-to-left for manga), or **Vertical scroll** (for tall webtoons). Flip pages with arrow keys, **hold `R`** to peek at the raw original page underneath, jump between pages via the thumbnail strip, or click **Open this page in Review** to fix a line on the spot.
- **Library tab:** Browse every series and chapter with cover thumbnails, search/filter by series, and export finished chapters as **`.cbz` archives** (with `ComicInfo.xml` metadata and optional credits/translator notes) or **plain numbered image folders**.

### 4. Series Memory & Glossary (Context-Aware)
Open the **Series memory** tab to control the story context Scanlate carries across chapters:
- **Glossary:** View proposed terms, edit translations, and **lock** important names or phrases so future chapters always translate them the same way. You can also **import or export a `.csv` glossary** from a spreadsheet before Chapter 1.
- **Characters:** View, edit, rename, or merge character profiles (including speech style and notes) so dialogue stays true to each character's voice.
- **Chapter summaries:** Review the running story summary Scanlate stores after each closed chapter so context stays grounded as the series grows.

### 5. Use From a Laptop or Phone on Your Home Network
To access Scanlate from another device on the same Wi-Fi without ever exposing your files to the public internet:
```powershell
scanlate ui --add-login alice
scanlate ui --lan
```
Open the LAN URL shown on the **Setup** tab and sign in.

### Everyday CLI Commands
Everything in the GUI is also available from the terminal:
```powershell
# Run one Japanese manga chapter (folder or .cbz)
scanlate run --series "My Series" --chapter 1 --input path/to/chapter

# Run a Korean webtoon / manhwa chapter (uses .venv-ko PaddleOCR automatically)
scanlate run --mode manhwa --series "My Webtoon" --chapter 1 --input path/to/strips

# Resume an interrupted run
scanlate run --series "My Series" --chapter 1 --continue

# Batch an entire folder of chapters in order
scanlate queue --series "My Series" --input path/to/series_folder

# Pick a translator or turn on SFX subtitles
scanlate run --series "My Series" --chapter 1 --input path/to/chapter --translator gemma4-12b --sfx subtitle

# Export an approved chapter to CBZ (--draft for unapproved, --format jpeg for smaller size)
scanlate cbz --series "My Series" --chapter 1

# Manage glossary & characters
scanlate glossary --series "My Series" --import seed.csv
scanlate glossary --series "My Series" --lock TERM=Translation
scanlate characters --series "My Series"
```

---

## Upcoming

- **Evaluation:** Compare all 3 translators on OpenMantra, add xCOMET-XL scoring, run the multi-chapter memory test, blind A/B human study, and post-editing check (plus a Japanese reader spot check).
- **SFX & TL Notes:** Spot-check more SFX subtitle labels and Translator's Notes pages in CBZ exports.
- **Comic Mode (`EN ↔ MS`):** Code is built; waiting on a test set and 10-page gate.
- **Redrawer Agent:** Dedicated art restoration for text over detailed art and hand-drawn SFX, plus optional brush/mask tools in Review.
- **More Languages:** Manhua (`ZH → EN`) and additional language pairs beyond JA, KO, EN, and MS.
- **Image Quality Upgrades:** Benchmark Real-ESRGAN upscaling and Diffusion inpainting on the GPU.
- **Smarter Translation Memory:** Upgrade similar-line lookup from character matching to semantic embeddings.

---

## Support & Donations

☕ **Buy a student a coffee**

Hi, I'm **Syafiq**, an Information Technology student building Scanlate and other open-source tools in my spare time. If Scanlate saved you time or helped with your workflow, a $5 tip (or any small contribution via **[Ko-fi](https://ko-fi.com/syffiq)** or **[GitHub Sponsors](https://github.com/sponsors/SYFFIQ)**) goes straight toward coffee, electricity, and keeping development going.

Everything in Scanlate stays **100% free and open source** — no features are ever paywalled. Thank you!

---

## License & Third-Party Notices

- **Scanlate:** Licensed under the **[GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE)**.
- **Showcase images & clips:** Sample manga pages from **Tojime no Siora** via the **OpenMantra** dataset (CC BY-NC 4.0).
- **Bundled font:** Comic Neue Bold (SIL Open Font License). See [fonts/README.md](fonts/README.md) to use your own fonts.
- **Models you download separately:** Each third-party model keeps its own license (e.g. Qwen3.5 / Apache-2.0, Gemma 4 / Gemma Terms of Use, manga-ocr / Apache-2.0, LaMa / Apache-2.0, Magi v2 / CC BY-NC-SA 4.0).
- **Privacy & copyright:** `work/`, `raws/`, `models/`, and `demo_out/` are ignored by git and stay local on your machine. Only translate material you have the right to use, and do not publish copyrighted raw or translated pages.
