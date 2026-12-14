# Figures and tables of the 2026 paper

How to regenerate every figure and table, and put them in the Word manuscript.
Written so that a new contributor, or a new Claude Code session, can start from
here. Two repositories are involved, expected side by side:

- `great_carbon_arbitrage` (this one, branch `nature-paper-2026`): the model.
- `carbon_arbitrage_website` (branch `main`): climate finance maps, bar charts
  and Table 1, in `for_nature_paper_2026/`, made from the data the website ships.

Both repositories are public. Do not commit the manuscript, `data_private/`, or
lists of text edits that quote the manuscript.

## Conventions

- **Horizons:** 2035, 2050, 2070, 2100. The first one was 2030 until December 2026.
- **Opportunity cost** has three components: the missed cash flows of the coal
  companies, the compensation of coal workers for lost wages (5 years of wage),
  and the retraining of coal workers. `ENABLE_WORKER_OPPORTUNITY_COST = 1` in
  `analysis_main.py` is the default; 0 gives the missed cash flows only, the
  older results. The figures of the website repository get the same two worker
  components from `for_nature_paper_2026/worker_costs.py`
  (`INCLUDE_WORKER_COSTS`). The data the website itself ships has only the first.
- The phase-out starts in 2024, and costs are discounted to 2022 at 2.8%.
  Benefits are not discounted.
- **Storage:** short and long storage are on, grid extension is off, except in
  the country scatter (Fig. 5), which has no storage.

## Environment

- Python needs `requirements.txt` plus `adjustText`, `lxml`, `Pillow` and
  `fontTools`. On the original machine: `/home/rht/code/venv/bin/python`.
- Run the scripts of this repository from its root. `data_private/` is required.
- Tables are drawn without LaTeX (do not install TeX Live) by
  [Weavon](https://github.com/weavon/weavon): `cargo install --locked weavon-cli`,
  version 0.3.1. `pdftoppm` (poppler) and the CMU Serif fonts are also needed;
  their paths are at the top of `render_paper_tables.py`.
- The website scripts also need `node`.
- The model takes several GB of memory. Run one model script at a time.

## What makes what

`image` is the file in `word/media/` of the manuscript. The numbering can change
whenever Word saves the file, so check it first with
`docx_tracked_edits.py dump`. W = `../carbon_arbitrage_website`.

| Item | image | File | Made by |
|---|---|---|---|
| Fig. 1 | 1 | `plots/exp16_34_combined.png` | `analysis_nature_paper_2026.py` |
| Table 1 | 2 | `plots/paper_table_1.png` | W `make_table_nature_2026.py`, then `render_paper_tables.py` |
| Fig. 2 | 3 | W `plots/climate_financing_map_storage.png` | W `make_climate_financing_map_figure.py` |
| Fig. 3 | 4 | W `plots/climate_financing_map_zoom.png` | W `make_climate_financing_zoom_figure.py` |
| Fig. 4 | 5 | W `plots/climate_finance_representations.png` | W `plot_climate_financing_barchart.py` |
| Fig. 5 | 6 | `plots/country_specific_scatter_part8_grid_worker_costs_no_storage.png` | `plot_country_scatter.py` |
| Methods Table 1 | 7 | static | |
| ED Table 1 | 8 | static | |
| ED Table 2 | 9 | `plots/paper_table_ed2.png` | `render_paper_tables.py` (baseline settings, typed in `BASELINE_SETTINGS`) |
| ED Table 3 | 10 | `plots/paper_table_ed3.png` | `analysis_start_year_shift.py`, then `render_paper_tables.py` |
| ED Fig. 1 | 11 | `plots/exp16_34_world_annotated_combined.png` | `plot_annotated_combined.py` |
| ED Table 4a, 4b | 12, 13 | `plots/paper_table_ed4{a,b}.png` | `replicate_sensitivity_table.py`, then `render_paper_tables.py` |
| ED Fig. 2 | 14 | `plots/carbon_arbitrage_opportunity.png` | `make_carbon_arbitrage_opportunity_plot()` in `../analysis_main.py` |
| ED Table 5 | 15 | `plots/paper_table_ed5.png` | `../compare_with_iea_ifc.py`, then `render_paper_tables.py` |

Fig. 1 and ED Fig. 1 show emissions only, so neither the horizon nor the
opportunity cost affects them.

## Regenerate everything

```bash
# 1. This repository
python nature_paper_2026/dump_worker_opportunity_costs.py   # writes W/data/worker_opportunity_costs_yearly.json
python nature_paper_2026/analysis_start_year_shift.py       # output/start_year_shift.json
python nature_paper_2026/replicate_sensitivity_table.py --battery --latex sensitivity_battery_on.tex
python compare_with_iea_ifc.py                              # plots/compare_with_iea_ifc.csv
python nature_paper_2026/plot_country_scatter.py
MPLBACKEND=agg python -c "import analysis_main as am; am.make_carbon_arbitrage_opportunity_plot()"

# 2. The website repository
cd ../carbon_arbitrage_website
python for_nature_paper_2026/make_table_nature_2026.py      # plots/table_nature_2026.csv
python for_nature_paper_2026/make_climate_financing_map_figure.py
python for_nature_paper_2026/make_climate_financing_zoom_figure.py
python for_nature_paper_2026/plot_climate_financing_barchart.py
cd -

# 3. Tables to PNG
python nature_paper_2026/render_paper_tables.py
```

The website's results have no 2035 horizon for avoided emissions. That value is
in `W/data/avoided_emissions_2035.json`, taken from `output/start_year_shift.json`
(see `EXTRA_EMISSIONS_PATH` in `make_table_nature_2026.py`). Update it by hand if
the model's emissions change or another horizon is added.

### Expected values

World, storage on, present value in trillion dollars:

| Up to | Cost | Cost without the worker components | Avoided emissions (GtCO2) |
|---|---|---|---|
| 2035 | 16.94 | 16.75 | 273.24 |
| 2050 | 23.80 | 23.53 | 459.65 |
| 2070 | 31.39 | 31.10 | 867.04 |
| 2100 | 36.37 | 36.07 | 1425.55 |

- Worker costs to 2100: compensation 0.294, retraining 0.007. Missed cash flows: 0.052.
- Break-even social cost of carbon to 2100: 25.51 $/tCO2 (25.30 without the
  worker components).
- The cost in `make_table_nature_2026.py` (website data plus worker costs) must
  equal that of `analysis_start_year_shift.py` (model) at every horizon.

## Update the Word manuscript

Close the file in Word and keep a copy of the original first.

```bash
# See where each image is
python nature_paper_2026/docx_tracked_edits.py dump IN.docx

# Swap images. Name each one explicitly instead of relying on the matching by
# similarity, which cannot tell versions of the same plot apart.
python update_docx_plots.py IN.docx -o IMAGES.docx \
    --skip image1 image7 image8 image11 \
    --force image2=plots/paper_table_1.png image3=../carbon_arbitrage_website/plots/climate_financing_map_storage.png ...

# Edit the text that quotes changed numbers, as tracked changes by "Claude"
python nature_paper_2026/docx_tracked_edits.py apply IMAGES.docx EDITS.json OUT.docx
```

- `update_docx_plots.py` is in the root of the original working copy and is not
  tracked by git. It replaces the image bytes and adapts the picture height.
- `apply` also verifies that rejecting the changes gives back the original text,
  and prints a word diff. The format of `EDITS.json` is in its docstring.
- After changing numbers, search the dumped text for every old value: they also
  occur in the abstract, the captions and the Methods. Check the panel letters
  and horizons of the captions against the figures. Horizons also occur in
  equations.
- Look at every swapped image, and open the result in Word before sending it.

## Pitfalls

- **Caches do not know the settings.** `cache/` file names depend on the git
  branch only. After changing the storage or worker flags, delete
  `cache/country_specific_data_part8_grid_git_<branch>_*.json` and
  `cache/g7eu_fiscal_cost_battery_coal_export_git_<branch>_*.json` before running
  `analysis_g7eu_*.py` or `analysis_advanced_*.py`. The `g7eu` ones of December
  2026 predate the worker costs, so those figures still exclude them.
  `plot_country_scatter.py` puts its settings in the cache names, but its caches
  must still be deleted after a change of the model.
- **Double counting.** Add worker costs either in the model (the flag) or
  afterwards, never both. Set the flag to 0 before regenerating website data
  with `analysis_for_website.py`, because `worker_costs.py` adds them on loading.
  The same holds for other code that adds the output of `coal_worker.calculate()`.
- `coal_worker.calculate()` starts in 2023, `calculate_yearly_costs()` in 2024
  like the phase-out, so their totals differ slightly (0.275 and 0.294 for the
  compensation).
- `analysis_simplified.py` and `public/` do not include the worker costs.
- W `dump_lcoe_proxy_climate_financing.py` prints a check value of 65.96, which
  needs the flag at 0 (66.44 with it). It also sets `ENABLE_NEW_METHOD`, which no
  longer has an effect: the setting is now `ENABLE_LCOE_PROXY`.
- The maps use the dataset with coal export (154 countries), the bar charts the
  one without (61 countries), so the values of a country differ between them.
- `replicate_sensitivity_table.py` prints MISMATCH for most rows with
  `--battery`: it compares with an older table without storage.
- The IEA-IFC annual averages for 2024-2035 are derived, not published; see
  `derive_iea_annual_2024_2035()`. One source number is a typo, noted there.
- Weavon 0.3.1 exits with 0 but gives blank pages for LaTeX tables that use
  `\resizebox`, and draws a grey grid around HTML tables. That is why
  `render_paper_tables.py` draws the tables as SVG. Always look at the PNGs.
- `plots/carbon_arbitrage_opportunity_relative.png` is not regenerated by the
  steps above and is out of date.

## Open decision

Fig. 5 has no storage costs while the rest of the paper does.
`plot_country_scatter.py --storage` makes the version with storage. It changes
which countries have a benefit above their cost: for the USA acting alone up to
2100, the benefit/cost ratio is 1.17 without storage and 0.94 with it. Either use
that version and revise the text, or say in the caption that storage is excluded.
