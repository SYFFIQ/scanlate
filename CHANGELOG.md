# Changelog

All notable changes to Scanlate will be documented in this file.

## [Unreleased]

### Added
- **Manhwa mode (`status: ready`):** Full Korean-to-English webtoon support (`--mode manhwa` and unlocked in both GUIs) with automatic gutter-based strip stitching, Lanczos upscaling, LaMa cleaning, romanised Korean honorifics/kinship guidance, and sentence-case lettering.
- **Isolated `.venv-ko` PaddleOCR subprocess worker:** `vision/paddle_worker.py` and `vision/paddle.py` run PaddleOCR out-of-process from `.venv-ko` (avoiding dependency conflicts with the main `.venv`), sharing one worker process across `PaddleLineDetector` and `PaddleOcrReader`, plus `scanlate doctor` `.venv-ko` verification.
- **Gradio Run parity:** Clear `(planned)` mode labels and bidirectional language-pair selector (`en -> ms` / `ms -> en`) matching the desktop app.
- **General image mode groundwork:** `PaddleLineDetector` wired for non-comic text detection.

### Fixed
- **QC / fix-round VRAM separation:** Release LLM models cleanly between cross-family QC and fix rounds so the translator and QC models never contend for 10 GB VRAM on back-to-back rounds.

## [0.1.0] - 2026-12-23

### Added
- **Multi-agent translation pipeline** orchestrated with LangGraph (`raw_prep -> read_pages -> clean -> reread -> sfx -> translate -> proofread -> typeset -> qc -> fix loop -> human_review -> close`) with SQLite checkpoints, crash resume, and per-series memory (`memory.sqlite` + snapshots).
- **Cross-family QC & local model support:** Qwen3.5-9B (Ollama), Gemma 4 12B (Ollama), and Gemma 4 26B-A4B (llama.cpp), with automatic cross-family QC selection.
- **Dual-GUI architecture:**
  - Primary native Tkinter desktop app (`scanlate gui` / `scanlate-gui`) with 8 tabs: background-scanned **Library** (closed-chapter fast-path + LRU thumbnail cache), decoupled **Run** (unified Folder/CBZ/Images pickers, interactive queue checklist, SFX subtitles, Comic `en <-> ms` language pairs, collapsible Advanced `RunOptions`, cross-restart `Continue`), **Review** (native Canvas rubber-band box drawing, Light editor, Risky lines `J`/`K`, Line history, Edit log), native Canvas **Reader** (One page, RTL/LTR Two-page spread, lazy Vertical scroll, Hold-`R` raw peek), **Series memory** (glossary CSV + character CRUD), **Evaluation** (post-editing stats + chrF++), **Blind A/B**, and **Setup**.
  - Browser / LAN companion (`scanlate ui`, Gradio 6) with decoupled Run target (`+ New series`), unified input preview, cross-restart `Continue`, and LAN authentication (`--lan` behind `--add-login`, never `share=True`).
- **Unified I/O:** Smart input inspector (`chapters.inspect_input`) for whole series folders, single chapter folders, `.cbz`/`.zip` archives, and image lists; CBZ (`cbz.export_chapters`) and plain numbered image-folder (`cbz.export_folder`) export.
- **Packaging & distribution:** Wheel-safe bundled defaults (`src/scanlation/defaults/`), `scanlate-gui` console-free Windows entrypoint, bootstrap installers (`install.bat`, `scripts/install.ps1`, `scripts/install.sh`), desktop launchers (`Launch Scanlate.bat`, `Launch Web UI.bat`), GitHub Actions CI, and **GNU AGPL-3.0-or-later** license.
