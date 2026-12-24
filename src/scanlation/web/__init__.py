"""The Gradio app's logic (phase 6), kept apart from its layout in `ui.py`.

Every function here is plain Python with no Gradio types, so it is tested without a
browser. Shared reading of the workspace stays in `gui/services.py`.

- `jobs.py`: the server-owned job manager (runs outlive the browser tab)
- `library.py`: series and chapters with their status
- `review.py`: the Review tab: page views, line boxes, edits, tickets, approval
- `editor.py`: the light editor: add or delete a box, a line's kind, size and breaks
- `reader.py`: the reader: pages, spreads, reading direction
- `access.py`: the login for use from another device on the local network
"""
