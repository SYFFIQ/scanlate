# Desktop and browser app guide

How to open Scanlate's apps and what every option does. For installation instructions, see
[README.md](README.md).

Scanlate provides two apps that share the same backend and `work/` workspace:

- **Desktop app (`scanlate gui`, primary)**: native Tkinter desktop window on your PC.
  No browser needed; includes a native Canvas reader, rubber-band box drawing, interactive
  queue checklist, character editor, and collapsible advanced run options.
- **Browser / LAN app (`scanlate ui`, companion)**: Gradio web app that opens in a browser
  locally or, behind a login, on another device on the same home network.

## 1. Opening the apps

1. Make sure Ollama is running (check with `ollama list`).
2. Start either app using the desktop launchers or from a terminal:

### Primary desktop app (`scanlate gui`)

Double-click **`Launch Scanlate.bat`** on Windows, or run:

```powershell
.\.venv\Scripts\Activate.ps1
scanlate gui
```

### Browser / LAN companion (`scanlate ui`)

Double-click **`Launch Web UI.bat`** on Windows, or run:

```powershell
.\.venv\Scripts\Activate.ps1
scanlate ui
```

Open **http://127.0.0.1:7860** in a browser. Leave the terminal window open: closing it stops
the server.

To use it from another device (laptop, phone) on the same Wi-Fi or LAN without ever creating
a public link (`share=True` is never enabled so raw pages stay private):

1. On the host PC, add a login once (saved as a salted hash in
   `~/.scanlation/ui_logins.json`):

   ```powershell
   scanlate ui --add-login alice
   ```

2. Start the app on the network:

   ```powershell
   scanlate ui --lan
   ```

3. On the other device, open `http://<host-pc-ip>:7860` and sign in. The Setup tab lists
   your PC's LAN addresses. If the page doesn't load, allow port 7860 in your firewall.

### Gradio start-up options

| Option | What it does |
| --- | --- |
| `--port 7861` | Use another port (default 7860) |
| `--config path/to/file.yaml` | Use a custom config file instead of `config/pipeline.yaml` |
| `--lan` | Listen on the local network behind login (refuses to start if no login exists) |
| `--add-login NAME` | Add a login (or change its password), then exit |
| `--remove-login NAME` | Remove a login, then exit |

### Trying it without a GPU

- **Desktop app (`scanlate gui`):** Tick **Fake models (no GPU)** in the top bar, then press
  **Run the demo** on the Run tab.
- **Browser app (`scanlate ui`):** Tick **Scripted models (no GPU)** on the Setup tab and
  press **Use these**, then press **Run the demo** on the Run tab.

Both run the complete pipeline on synthetic pages with stand-in models so you can learn the
workflow before installing GPU models.

## 2. The top bar

Every browsing tab reads from the series and chapter chosen in the top bar.

- **Series**: a series folder in `work/`. Pick one to browse Library, Reader, Review, Series
  memory, or Evaluation without disturbing the chapter you are setting up on the Run tab.
- **Chapter**: a chapter of that series.
- **Open**: loads that series and chapter into Review and Reader.
- **+ New work** (desktop app): jumps to the Run tab with a clean target for a new series or
  chapter.

The status line shows the active job, if any. Only one GPU job runs at a time, and browsing
other chapters stays unlocked while a job runs.

## 3. Library tab

Lists all series and chapters in `work/`, with cover thumbnails and a summary table (pages,
status, tickets, translator, run time). Closed chapters load via a fast path from
`chapter_report.json`.

| Button | What it does |
| --- | --- |
| Refresh | Reload the library list |
| + New series / run | (Desktop) Jump to Run with a fresh target |
| Read | Open the selected chapter in the Reader tab |
| Review | Open it in the Review tab |
| Continue | Resume a paused or stopped chapter from its saved checkpoint |
| Open Folder | (Desktop) Open the chapter's folder in your file manager |
| Export CBZ | Pack the finished chapter as a `.cbz` archive in `work/<series>/export/` (closed chapters only) |
| Export Draft CBZ / Export a draft | Pack a `.cbz` of the chapter as it is now, even before approval |
| Export Image Folder… / Export image folder | Write numbered typeset pages to a plain folder under `work/<series>/export/` (or a chosen folder in desktop) |

## 4. Run tab: translating a chapter or series

Fill in the left side, then press **Run chapter** (or **Run queue**). Progress shows on the
right.

### Target and unified input

- **Target series** and **Target chapter**: decoupled from the top bar so browsing Library or
  Reader never overwrites your run target. Press **New** (desktop) or **+ New series**
  (Gradio) to start a new series cleanly.
- **Raw input**: in the desktop app, pick **Folder…**, **CBZ…**, or **Images…** (or paste a
  path); in Gradio, enter a path or upload images / a `.cbz`. The input inspector
  auto-detects:
  - a **single chapter folder** or **`.cbz`/`.zip`** archive (populates Target series/chapter
    when blank),
  - a **series folder** containing multiple chapter folders and/or `.cbz` archives, or
  - **individual image files**.
- **Queue checklist / preview**: when you pick a series folder, the desktop app shows an
  interactive checklist (click a row or press `Space` to include/skip chapters) and Gradio
  shows a chapter preview table. Tick **Stop queue if a chapter pauses for review** (or
  **Stop the queue when a chapter pauses for review**) to pause on review, and **Rerun
  chapters that are already closed** to redo closed chapters.

### Options

**Mode**: sets reading direction, language pair, and style guide.

| Mode | Status | Use it for |
| --- | --- | --- |
| Manga | Ready | Japanese manga to English. Right to left; keeps honorifics (`-san`, `-senpai`), given name first |
| Manhwa | Ready | Korean webtoons to English. Automatic strip stitching, left to right, sentence case (uses `.venv-ko` PaddleOCR worker) |
| Comic | Planned | Western comics, English to Malay (`en -> ms`) or Malay to English (`ms -> en`) |
| General image | Planned | Single images / posters with text |

Once a series runs in a mode, the mode is bound to that series. When you choose raw input, a
note under Mode may suggest a mode from page shapes. In Comic mode, both the desktop and
browser apps let you pick the **Language pair** (`en -> ms` or `ms -> en`).

**Translator**: chooses the translation model.

| Choice | Notes |
| --- | --- |
| As in the config file | Default (`qwen3.5:9b`) |
| Fast: Qwen3.5-9B (Ollama) | Everyday choice (~12 s/page on 10 GB VRAM) |
| Balanced: Gemma 4 12B (Ollama) | Strong wording/names (~20 s/page; uses ~10 GB VRAM) |
| Best: Gemma 4 26B-A4B (llama.cpp) | Highest quality (~34 s/page; requires `llama-server` running) |

QC always uses a different model family from the translator to prevent self-review bias.

**Preset**: use `full` for real work; other presets (`b1`, `bmt`, `no_memory`, `no_image`,
`no_proofreader`, `no_qc`, `same_family_qc`) exist for ablation and benchmarking.

**Human review**: controls when runs pause before closing (`As in the config file`, `Pause
only when tickets remain`, `Always pause before closing`, or `Never pause`).

**SFX subtitles**: places a small English word beside each sound effect without erasing art
(off by default).

**Advanced run options** (desktop, collapsible): override **Temperature**, **Thinking**
(`off` / `on`), **Max QC fix rounds**, and **Min context length**; persisted in
`run_settings.json` for `Continue` across restarts.

**Series memory (pin to a snapshot)**: normally uses and updates live series memory. Pick a
snapshot (saved after each chapter closes) to run against an earlier memory state.

### Buttons and progress

| Button | What it does |
| --- | --- |
| Run chapter / Run queue | Start the run or chapter queue (one GPU job at a time) |
| Continue | Resume a paused or stopped chapter from its saved checkpoint across restarts |
| Stop after this stage | Stop cleanly after the current stage finishes; Continue picks up later |
| Run the demo | Full pipeline on synthetic pages (no GPU) |

## 5. Review tab: checking and fixing a chapter

The page on the left, its script and controls on the right.

### Page view

- **View**: `Typeset`, `Raw`, `Clean`, `Mask`, or `Raw | Typeset`.
- **Click to**: *Pick a line* selects a bubble; *Draw a box* adds a missed text box (drag a
  rubber-band box in desktop, or click two corners in Gradio). **Kind of a drawn box** sets
  the new block's kind.
- **Line boxes** and **Panels** toggle outlines.
- **Previous / Next** step between pages.

### Fixing a line

1. Select a line on the page or in the **Lines** table.
2. If OCR misread the source text, edit **Source text** and press **Re-translate this line**.
3. Or edit **Translation** directly (**Revert line** / **Undo my edit** reverts that line).
4. Press **Apply edits** (or **Approve and close chapter** when paused at human review) to
   save and re-typeset. **Discard edits** discards unapplied edits.

### Light editor

- **Kind** + **Set kind**: change block kind (`dialogue`, `thought`, `narration`, `sfx`,
  `free_text`, etc.).
- **Font size (px)** + **Manual line breaks** + **Set lettering**: override automatic
  lettering fit.
- **Delete this box**: tick **Yes, this box is not text**, then delete to restore the art.

### Risky lines, QC tickets, Line history and Edit log

- **Risky lines**: lists open/escalated tickets, OCR flags, and notes in reading order. Press
  **J** (next) and **K** (previous) whenever focus is not inside a text input.
- **QC tickets**: all tickets with a **This page only** filter.
- **Line history**: edit history for the selected block.
- **Edit log**: full chapter edit log used for post-editing metrics.

## 6. Reader tab

- **Layout**: `One page`, `Two-page spread` (right page first for RTL manga), or `Vertical
  scroll` (lazy-rendered for tall manhwa strips).
- Arrow keys turn pages (`←` turns forward in RTL manga).
- Hold **R** to peek at the raw page underneath.
- **Open this page in Review** jumps straight to that page in Review.
- Click any thumbnail in the bottom strip to jump to that page.

## 7. Series memory tab

- **Glossary**: search terms and lock translations (**Lock term**).
- **Export CSV…** / **Import CSV…**: edit or seed a glossary in any spreadsheet.
- **Characters**: inspect character names, readings, speech style, and notes; in the desktop
  app use **Edit / Rename…** or **Delete** (guarded while a job runs on the same series).
- **Chapter summaries**: summaries of closed chapters.

## 8. Evaluation tab

- Chapter report and **Post-editing** stats (lines touched/changed, character edit rate,
  source corrections, review wait & active minutes).
- **Export to JSONL…**: export source, draft, and final lines.
- **chrF++**: score hypotheses against reference translations.
- **Summarise votes**: totals and Krippendorff's alpha from Blind A/B CSVs.

## 9. Blind A/B tab

Compare two folders of typeset pages with matching filenames in shuffled left/right order
and log votes to CSV (arrow keys vote in desktop; multi-rater over LAN in Gradio `--lan`).

## 10. Setup tab

Shows active config values and runs `scanlate doctor` checks. In Gradio, also toggles
**Scripted models (no GPU)** (**Use these**) and displays local/LAN URLs.

## 11. Troubleshooting

| Problem | What to do |
| --- | --- |
| `scanlate` is not recognised | Activate `.venv` first (`.\.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`) |
| `--lan` refuses to start | Add a login first: `scanlate ui --add-login NAME` |
| Port 7860 already in use | Close the other instance or run `scanlate ui --port 7861` |
| Another device can't open the LAN URL | Check the LAN address on Setup and allow port 7860 in your firewall |
| Run fails immediately | Run `scanlate doctor`; usually Ollama isn't running or the model isn't pulled |
| Out of GPU memory | Close other GPU-heavy apps and use `qwen3.5-9b` |
| Run paused before closing | Human review is enabled — open the **Review** tab, inspect tickets, and press **Approve and close chapter** |
