# Fonts

With no font configured the typesetter uses the bundled **Comic Neue Bold** (SIL Open Font
License, licence text in `src/scanlation/assets/fonts/ComicNeue-OFL.txt`).

To use your own, put `.ttf` / `.otf` files here and name them in `config/pipeline.yaml`:

```yaml
typeset:
  fonts:
    default: fonts/YourDialogueFont.ttf
    narration: fonts/YourNarrationFont.ttf
    free_text: fonts/YourSfxFont.ttf
```

Keys are block kinds: `dialogue`, `thought`, `narration`, `sfx`, `sign`, `free_text`,
plus `default` for anything not listed.

Check each font's licence before using it in the FYP demo or report. Fonts under the SIL
Open Font License (for example on Google Fonts) are safe to use and to cite.
