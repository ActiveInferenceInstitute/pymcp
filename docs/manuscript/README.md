# A Transport-Independent Contract for PyMDP Active Inference

## Reading the cover

Before running Template stage 03, stage the page-two figure from the repository root. The cover itself resolves directly from the manuscript directory.

```sh
mkdir -p output/figures
cp docs/manuscript/figures/steps.png docs/manuscript/figures/figure_registry.json output/figures/
```

[When does an action take effect?](front_steps.md) follows the title page. Rebuild its [source diagram](figures/steps.svg) with the same command using `steps` in place of `cover`.

The likelihood uses observation and state axes. The transition adds an action axis. State priors and signed outcome utilities are one dimensional.

The [editable drawing](figures/cover.svg) supplies the [print image](figures/cover.png). To rebuild it from this directory, run `rsvg-convert -w 2240 -o figures/cover.png figures/cover.svg`.


This technical manuscript documents the wrapper contract over the native PyMDP agent and the evidence it retains.



The numbered Markdown sections assemble in filename order. `config.yaml` defines
publication metadata and PDF output. `preamble.md` supplies LaTeX configuration,
and `references.bib` supplies machine-readable citations.

## Render and verify

From the root of a clean source checkout, with Git, uv, Pandoc, XeLaTeX, BibTeX,
and the [Template LaTeX dependencies](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/guides/startup-and-setup.md):

```bash
source_checkout="$(pwd -P)"
slug="$(basename "$source_checkout")"
renderer_checkout="$(mktemp -d)/template"
git init -q "$renderer_checkout"
git -C "$renderer_checkout" remote add origin https://github.com/docxology/template.git
git -C "$renderer_checkout" fetch --depth=1 --filter=blob:none origin 87704feae0a4490ef7dad9c931d268e8c30273c2
git -C "$renderer_checkout" sparse-checkout set docs infrastructure scripts
git -C "$renderer_checkout" checkout --detach FETCH_HEAD
cd "$renderer_checkout"
uv sync --locked --no-dev
mkdir -p projects/working
ln -s "$source_checkout" "projects/working/$slug"
uv run --no-sync python scripts/pipeline/stage_03_render.py --project "working/$slug"
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project "working/$slug"
```

Read the assembled PDF at `output/pdf/${slug}_combined.pdf` in the source checkout.
Its validation report and source-bound provenance receipt are in `output/reports/`.
The build writes generated artifacts under `output/`. Use a disposable source
checkout if the project is already using that directory for other output.
