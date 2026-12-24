"""Evaluation tab: the chapter report, line export, chrF++ and the A/B vote summary."""

from __future__ import annotations

import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING, Any

from ..eval import ab_summary, score_files
from . import services, theme
from .services import ChapterView
from .widgets import fill_table, make_table, path_row

if TYPE_CHECKING:
    from .app import App

STATS = (
    ("pages", "Pages"),
    ("blocks", "Lines"),
    ("qc_rounds", "QC fix rounds"),
    ("unresolved_tickets", "Unresolved tickets"),
    ("overflow_rate", "Overflow rate"),
    ("leftover_text_rate", "Leftover-text rate"),
    ("llm_calls", "LLM calls"),
    ("llm_seconds", "LLM time"),
    ("prompt_tokens", "Prompt tokens"),
    ("completion_tokens", "Completion tokens"),
)
POSTEDIT_KEYS = (
    "lines_touched",
    "lines_changed",
    "char_edit_rate",
    "source_corrections",
    "review_wait_minutes",
    "active_minutes",
)
TEXT_TYPES = [("Lines", "*.jsonl *.txt"), ("All files", "*.*")]
CSV_TYPES = [("CSV", "*.csv"), ("All files", "*.*")]


class EvalTab(ttk.Frame):
    def __init__(self, master: tk.Misc, app: App):
        super().__init__(master, padding=14)
        self.app = app
        self.view: ChapterView | None = None
        self.report_var = tk.StringVar()
        self.terms_var = tk.StringVar()
        self.hyp_var = tk.StringVar()
        self.ref_var = tk.StringVar()
        self.votes_var = tk.StringVar()
        self.export_var = tk.StringVar()
        self.score_var = tk.StringVar()
        self.ab_var = tk.StringVar()
        self.postedit_var = tk.StringVar(value="")
        self.stat_vars = {key: tk.StringVar(value="–") for key, _ in STATS}
        self.postedit_vars = {key: tk.StringVar(value="–") for key in POSTEDIT_KEYS}

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(0, weight=1)
        self._build_report().grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self._build_tools().grid(row=0, column=1, sticky="nsew")

    def _build_report(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(4, weight=1)
        ttk.Label(frame, text="Chapter report", style="Heading.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            frame, textvariable=self.report_var, style="Muted.TLabel", wraplength=theme.px(700)
        ).grid(row=1, column=0, sticky="w", pady=(2, 10))
        grid = ttk.Frame(frame)
        grid.grid(row=2, column=0, sticky="ew")
        per_row = 5
        for index, (key, caption) in enumerate(STATS):
            card = ttk.Frame(grid, style="Card.TFrame", borderwidth=1, padding=(12, 10))
            card.grid(
                row=index // per_row,
                column=index % per_row,
                sticky="nsew",
                padx=(0, 8),
                pady=(0, 8),
            )
            ttk.Label(card, textvariable=self.stat_vars[key], style="CardStat.TLabel").pack(
                anchor="w"
            )
            ttk.Label(card, text=caption, style="CardSmall.TLabel").pack(anchor="w")
            grid.columnconfigure(index % per_row, weight=1, uniform="stat")

        post_card = ttk.Frame(frame, style="Card.TFrame", borderwidth=1, padding=(12, 8))
        post_card.grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=(0, 4))
        post_card.columnconfigure(0, weight=1)
        ttk.Label(post_card, text="Post-editing", style="CardBold.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            post_card,
            textvariable=self.postedit_var,
            style="CardSmall.TLabel",
            wraplength=theme.px(700),
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        lower = ttk.Frame(frame)
        lower.grid(row=4, column=0, sticky="nsew", pady=(8, 0))
        lower.columnconfigure(0, weight=1)
        lower.rowconfigure(1, weight=1)
        ttk.Label(lower, text="Tickets", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
        table, self.breakdown = make_table(
            lower,
            [
                ("group", "Grouped by", 150, False),
                ("key", "Value", 200, True),
                ("n", "Tickets", 80, False),
            ],
            height=8,
        )
        table.grid(row=1, column=0, sticky="nsew", pady=(4, 0))
        ttk.Label(
            lower, textvariable=self.terms_var, style="Muted.TLabel", wraplength=theme.px(700)
        ).grid(row=2, column=0, sticky="w", pady=(10, 0))
        return frame

    def _build_tools(self) -> ttk.Frame:
        frame = ttk.Frame(self)
        frame.columnconfigure(0, weight=1)

        box = ttk.LabelFrame(frame, text="Export this chapter's lines")
        box.grid(row=0, column=0, sticky="ew")
        ttk.Label(
            box,
            text="One JSON object per line: source, first draft, final translation. Use it as "
            "the hypotheses file below, or open it in a spreadsheet.",
            style="Small.TLabel",
            wraplength=theme.px(420),
        ).pack(anchor="w")
        self.export_button = ttk.Button(box, text="Export to JSONL…", command=self.export)
        self.export_button.pack(anchor="w", pady=(8, 0))
        ttk.Label(
            box, textvariable=self.export_var, style="Ok.TLabel", wraplength=theme.px(420)
        ).pack(anchor="w", pady=(6, 0))

        box = ttk.LabelFrame(frame, text="chrF++ against reference translations")
        box.grid(row=1, column=0, sticky="ew", pady=(14, 0))
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text="Hypotheses (exported .jsonl, or text with one line per segment)").grid(
            row=0, column=0, sticky="w"
        )
        path_row(box, self.hyp_var, kind="file", title="Hypotheses", filetypes=TEXT_TYPES).grid(
            row=1, column=0, sticky="ew", pady=(2, 8)
        )
        ttk.Label(box, text="References (text, one line per segment, same order)").grid(
            row=2, column=0, sticky="w"
        )
        path_row(box, self.ref_var, kind="file", title="References", filetypes=TEXT_TYPES).grid(
            row=3, column=0, sticky="ew", pady=(2, 8)
        )
        ttk.Button(box, text="Score", command=self.score).grid(row=4, column=0, sticky="w")
        self.score_label = ttk.Label(box, textvariable=self.score_var, wraplength=theme.px(420))
        self.score_label.grid(row=5, column=0, sticky="w", pady=(6, 0))

        box = ttk.LabelFrame(frame, text="Blind A/B study results")
        box.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text="Votes file written by the Blind A/B tab").grid(
            row=0, column=0, sticky="w"
        )
        path_row(box, self.votes_var, kind="file", title="Votes CSV", filetypes=CSV_TYPES).grid(
            row=1, column=0, sticky="ew", pady=(2, 8)
        )
        ttk.Button(box, text="Summarise votes", command=self.summarise).grid(
            row=2, column=0, sticky="w"
        )
        self.ab_label = ttk.Label(
            box, textvariable=self.ab_var, wraplength=theme.px(420), justify="left"
        )
        self.ab_label.grid(row=3, column=0, sticky="w", pady=(6, 0))
        return frame

    # ---- app hooks
    def refresh(self, view: ChapterView) -> None:
        self.view = view
        report = view.report
        if not self.votes_var.get().strip():
            self.votes_var.set(str(Path(view.cfg.work_dir) / "ab_votes.csv"))
        self.export_button.configure(state="normal" if view.pages else "disabled")
        for key, _ in STATS:
            self.stat_vars[key].set(self._format(key, report.get(key)) if report else "–")
        post = (report or {}).get("post_editing") or {}
        if post:
            self.postedit_vars["lines_touched"].set(str(post.get("lines_touched", 0)))
            self.postedit_vars["lines_changed"].set(str(post.get("lines_changed", 0)))
            self.postedit_vars["char_edit_rate"].set(
                self._format("char_edit_rate", post.get("char_edit_rate", 0.0))
            )
            self.postedit_vars["source_corrections"].set(str(post.get("source_corrections", 0)))
            self.postedit_vars["review_wait_minutes"].set(
                f"{float(post.get('review_wait_minutes', 0.0)):.1f} min"
            )
            self.postedit_vars["active_minutes"].set(
                f"{float(post.get('active_minutes', 0.0)):.1f} min"
            )
            self.postedit_var.set(
                "  ·  ".join(
                    [
                        f"{self.postedit_vars['lines_touched'].get()} line(s) touched "
                        f"({self.postedit_vars['lines_changed'].get()} changed)",
                        f"char edit rate {self.postedit_vars['char_edit_rate'].get()}",
                        f"{self.postedit_vars['source_corrections'].get()} source correction(s)",
                        f"wait {self.postedit_vars['review_wait_minutes'].get()}",
                        f"active {self.postedit_vars['active_minutes'].get()}",
                    ]
                )
            )
        else:
            for key in POSTEDIT_KEYS:
                self.postedit_vars[key].set("–")
            self.postedit_var.set("No post-editing recorded." if report else "")
        rows: list[tuple[str, str, Any]] = []
        if report:
            self.report_var.set(
                f"{view.series}, chapter {view.chapter}, closed {report.get('finished_at', '')}."
            )
            for group, key in (
                ("Category", "tickets_by_category"),
                ("Found by", "tickets_by_source"),
                ("QC round", "tickets_by_round"),
            ):
                for name, count in (report.get(key) or {}).items():
                    rows.append((group, str(name).replace("_", " "), count))
            locked = report.get("newly_locked_terms") or []
            candidates = report.get("lock_candidates") or []
            notes = []
            if locked:
                notes.append("Terms locked at chapter close: " + "; ".join(locked))
            if candidates:
                notes.append("Ready to lock by hand (Series memory tab): " + "; ".join(candidates))
            self.terms_var.set("\n".join(notes))
        else:
            self.terms_var.set("")
            self.report_var.set(
                "No report yet. It is written when the chapter closes."
                if view.series
                else "Pick a series and chapter at the top."
            )
        fill_table(self.breakdown, rows)

    def set_busy(self, busy: bool) -> None:
        pass

    @staticmethod
    def _format(key: str, value: Any) -> str:
        if value is None:
            return "–"
        if key.endswith("_rate"):
            return f"{float(value):.1%}"
        if key == "llm_seconds":
            return services.format_duration(float(value))
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    # ---- actions
    def export(self) -> None:
        view = self.view
        if view is None or not view.pages:
            return
        name = f"{view.ws.series_dir.name}_{view.ws.root.name}_lines.jsonl"
        chosen = filedialog.asksaveasfilename(
            parent=self,
            title="Export lines",
            initialfile=name,
            defaultextension=".jsonl",
            filetypes=[("JSON lines", "*.jsonl")],
        )
        if not chosen:
            return
        try:
            count = services.export_chapter(view.ws, chosen)
        except OSError as exc:
            self.export_var.set(f"Could not write the file: {exc}")
            return
        self.export_var.set(f"{count} line(s) written to {chosen}")
        self.hyp_var.set(chosen)

    def score(self) -> None:
        hyp, ref = self.hyp_var.get().strip(), self.ref_var.get().strip()
        if not hyp or not ref:
            self._result(self.score_label, self.score_var, "Choose both files first.", False)
            return
        self._result(self.score_label, self.score_var, "Scoring…", True)

        def done(result: tuple[float, int]) -> None:
            score, segments = result
            self._result(
                self.score_label,
                self.score_var,
                f"chrF++ {score:.2f} over {segments} segments",
                True,
            )

        def failed(error: BaseException) -> None:
            if isinstance(error, ImportError):
                text = 'chrF++ needs sacrebleu. Install it with:  pip install -e ".[eval]"'
            else:
                text = f"{type(error).__name__}: {error}"
            self._result(self.score_label, self.score_var, text, False)

        self.app.jobs.side(lambda: score_files(hyp, ref), done, failed)

    def summarise(self) -> None:
        path = self.votes_var.get().strip()
        try:
            summary = ab_summary(path)
        except (OSError, KeyError, ValueError) as exc:
            self._result(self.ab_label, self.ab_var, f"Could not read the votes: {exc}", False)
            return
        if not summary["votes"]:
            self._result(self.ab_label, self.ab_var, "The file has no votes yet.", False)
            return
        wins = summary["win_rate"]
        alpha = summary["krippendorff_alpha"]
        lines = [
            f"{summary['votes']} vote(s) on {summary['items']} page(s) by "
            f"{len(summary['raters'])} rater(s): {', '.join(summary['raters'])}",
            "  ·  ".join(
                f"{label} {wins.get(key, 0):.0%}"
                for key, label in (("A", "System A"), ("B", "System B"), ("tie", "No difference"))
            ),
            "Krippendorff's alpha: "
            + (
                "needs at least two raters on the same pages"
                if math.isnan(alpha)
                else f"{alpha:.3f}"
            ),
        ]
        self._result(self.ab_label, self.ab_var, "\n".join(lines), True)

    @staticmethod
    def _result(label: ttk.Label, variable: tk.StringVar, text: str, ok: bool) -> None:
        label.configure(style="TLabel" if ok else "Error.TLabel")
        variable.set(text)
