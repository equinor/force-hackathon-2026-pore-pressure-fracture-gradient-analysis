# Well Data Extraction Instructions (Pore Pressure Planning)

These instructions say how to build one structured JSON file and one pore pressure plot PNG per well. The files support pore pressure plots for exploration well planning on the Norwegian North Sea, Block 30/7.

---

## 1. Goal

For each well, extract everything needed to understand pore pressure and drilling risk in the region:

- **Well design:** RKB, water depth, TD, hole sizes, casing and liners, deviation, rig and dates.
- **Mud weight:** by hole section and by depth.
- **Pore pressure:** measured values (RFT/MDT/FMT, DST) or estimates.
- **Strength tests:** LOT, FIT, XLOT and minifrac.
- **Incidents:** kicks, losses, stuck pipe, gas, wellbore instability.
- **Geology:** formation tops and lithology.
- **The pore pressure plot image.**

Every value must be traceable to its source file. Every judgement made by the extractor must be logged.

---

## 2. Inputs and file discovery

1. Scan **every** folder that holds the well. Data may be split across several delivered folders given the root folder. Typical sub-folders are `WELL`, `DRILLING`, `TEST_FLUID_AND_PRESSURE`, `WELL_PATH` and `WELL_LOG`.
2. Ignore `__MACOSX` and `.DS_Store`.
3. List every file belonging to the well, with:
   - folder
   - size
   - hash
   - number of copies
4. Byte-identical copies count as one source. Record the number of copies.
5. Give each distinct source an id (`S1`, `S2`, …). Record it in `meta.source_files` and `meta.file_inventory`.

File types and how to read them:

| Type | How to read |
|---|---|
| `.JSON` (OCR of a PDF) | **Read first.** Use `pages[].OCR` text, `pages[].AI` (tags, `figure_details`, `has_figures`) and `page_metadata`. |
| `.PDF` | **Fallback** when the JSON is missing information or has garbled OCR. Also used for images. Read with PyMuPDF. |
| `.XLSX` | Scan **all sheets**. Record the sheet name and sheet number (1-based position in the workbook). |
| `.CSV` | Same content as the XLSX. Note it as `file_also`. |
| `.TIF` | Convert to PNG and view it. It may be the pore pressure plot. |
| `.TXT` (deviation), `.REP`, `.QC`, `.LAS` | Parse as text. Record what is and is not present. |

---

## 3. Provenance rules (mandatory)

Every extracted value carries a `source` (single) or `sources` (list) object:

```json
{
  "file": "30_7-1_30-07-01_PB-706-0373.PDF",
  "file_also": "30_7-1_30-07-01_PB-706-0373.JSON",
  "source_id": "S1",
  "pdf_page": 36,
  "printed_page": 26,
  "section": "6.3 Mud report",
  "what": "optional: what this source shows"
}
```

- `file` is the exact source file name. It is always present.
- `pdf_page` is the 1-based PDF page, i.e. JSON `page_no + 1`.
- `printed_page` is the number printed on the page; use `null` if there is none.
- `section` is the chapter, section, table or figure name.
- For **Excel** sources, also add `sheet` (name), `sheet_number` (1-based) and `sheet_count`. For example: `"sheet": "PP_FG_OG", "sheet_number": 5, "sheet_count": 21`.
- In free text, always write a source id together with its file name: `S1 [30_7-1_30-07-01_PB-706-0373.PDF]`. Never write a bare `S1`.
- Wherever a field has `decision_ref`, add `decision_source_files` next to it, listing the files behind those decisions.
- Keep values exactly as they appear in the source.
- Never estimate or invent a value. If something is missing, record it in `data_quality.not_found`.

---

## 4. Decisions log (mandatory)

Log every conflict, interpretation, assumption, rejected value or data-quality call in `data_quality.decisions_log`. Number the entries `D1`, `D2`, …:

```json
{
  "id": "D22",
  "type": "conflict | interpretation | assumption | data_quality",
  "field": "path.in.json",
  "sources_say": [
    {"value": "...", "where": "S3 [file.XLSX] ... [XLSX sheet 5 'PP_FG_OG']",
     "files": ["file.XLSX"], "xlsx_sheets": [{"sheet": "PP_FG_OG", "sheet_number": 5}]}
  ],
  "used": "what was kept",
  "reason": "why",
  "confidence": "high | medium | low",
  "review": "yes | no",
  "source_files": ["..."]
}
```

- Every affected field points back to its entry with `decision_ref` (plus `decision_source_files`).
- Typical cases:
  - date differences
  - KB/water-depth differences
  - depth differences between report and database
  - duplicated or prognosis tables mislabelled as measured
  - OCR errors
  - unit or depth-reference ambiguity
  - well-name variants
  - duplicate files
  - absence of pressure data

---

## 5. Source priority

There is no file source priority. You can use your best judgement to choose a priority file if you have conflicts. 

1. Check whether a table is measured data or a digitised pre-drill plan.
2. When sources disagree, keep the primary value, list all of them in `sources_say`, and log a decision.

---

## 6. Output JSON structure (`data\<well>.json`, e.g. `30_7-1.json`)

| Key | Content |
|---|---|
| `meta` | `well`, `document`, `doc_id`, `conventions`, `extraction_method`, `decisions_note`, `source_files[]` (id, role, type, path, file_name), `file_inventory.files[]` (id, file, file_also, folder, copies, size, what was scanned; for XLSX, `sheets[]` with `sheet_number` and `sheet`) |
| `well_design` | `rkb_to_msl_m`, `water_depth_m`, `total_depth` (md/tvd), `hole_sizes[]`, `casing_and_liners[]` (size, grade, weight, shoe MD/TVD, liner, cement), `deviation`, `rig`, `dates`, plus cross-checks against other files (`header_cross_check`, `casing_cross_check`, …) |
| `mud_weight` | `mud_system`, `by_section[]`, `by_depth[]` (depth, mw_sg, rheology), cross-checks, `pre_drill_plan_from_plot` (only if a prognosis exists, labelled `used_as_measured: false`) |
| `pore_pressure` | measured points (depth, pressure, gradient, method, source) or a `note` explaining why none exist; `plot_png` with the relative path of the exported plot |
| `strength_tests` | LOT/FIT/XLOT entries (depth, EMW sg, type, MW at test, source) or a note that none exist; `planned_frac_gradient` if read from a plan plot (confidence stated) |
| `incidents[]` | `type` (kick, loss_of_circulation, stuck_pipe, gas, …), `depth_md_m`, `date`, `mw_sg`, `description`, `lost_time`, `sources[]`, `other_sources[]`, `note` (pressure significance), `decision_ref` |
| `geology` | formation tops and lithology with sources, or a note that none exist |
| `images` | `folder`, `format`, `note`, `count`, `list[]` (see section 7) |
| `data_quality` | `decisions_log[]`, `needs_manual_check[]`, `not_found[]`, `documents[]` (per-file quality, e.g. OCR condition) |

Conventions:
- Use `null` for unknown values. Do not leave out the key.

---

## 7. Image (pore pressure plot only)

Export **the pore pressure plot**.

1. Search for it in this order:
   - TIF or other image files in `TEST_FLUID_AND_PRESSURE` (e.g. `*_FM_PRESS_COMPUTED_MD_EWL_PLOT_*.TIF`)
   - then the PDF figures. Use JSON `AI.figure_details` and tags with keywords such as *pore pressure, pressure gradient, mud weight vs depth, EMW, formation pressure, frac gradient*.
2. Export it as PNG to `data\images\<well>\<source_file_stem>.png`.
   - TIF: native resolution.
   - PDF: crop at 200 dpi using the JSON figure bounding box (pixel → PDF point scaling). Use the full page if there is no box or the crop cuts the title.
3. Add it to `images.list[]`:

```json
{
  "png": "30_7-1_FM_PRESS_COMPUTED_MD_EWL_PLOT_1.png",
  "category": "pore_pressure_mw_frac_plot",
  "title": "as printed on the plot",
  "description": "what the plot shows, depth range, curves",
  "source": {"file": "...TIF", "folder": "TEST_FLUID_AND_PRESSURE", "page": 1},
  "crop": "full image | figure bounding box | full page",
  "digitised_data": {"file": "...HQPD_1.XLSX", "sheet": "PP_FG_OG", "sheet_number": 5},
  "decision_ref": ["D31", "D22"],
  "decision_source_files": ["..."]
}
```

4. Link it from `pore_pressure.plot_png`.
5. State whether it is measured data or a pre-drill estimate. If no true pore pressure plot exists, export the closest one and log a decision (as in D31).
6. Do not export any other images.


Note: There may be multiple pore pressure plots.

---

## 8. Workflow per well

1. Discover all files and build the inventory (section 2).
2. Read the final well report JSON, using the PDF where OCR is weak.
3. Read the drilling and mud reports. Cross-check MW, losses and dates. Log OCR problems.
4. Read every sheet of the HQPD XLSX files. Compare with the CSVs and the report. Record sheet numbers.
5. Read the deviation, REP, QC and LAS files. Record what exists and what is missing.
6. Resolve conflicts and write the decisions log.
7. Export the pore pressure plot PNG.
8. Write `data\<well>.json` (UTF-8, indent 2, `ensure_ascii=False`).
9. Validate (section 9).

---

## 9. Validation checklist

- [ ] The JSON loads without errors.
- [ ] Every `source`/`sources` object has `file`. Every PDF source has `pdf_page`.
- [ ] Every XLSX source has `sheet` and `sheet_number`.
- [ ] No bare `S#` in free text. Each is written as `S# [file name]`.
- [ ] Every `decision_ref` exists in `decisions_log` and has `decision_source_files`.
- [ ] Every conflict between sources has a decision entry.
- [ ] Missing data types (no LOT, no RFT, no tops, no logs) are listed in `not_found` with the files checked.
- [ ] If extracted PNGs is in `data\images\<well>\`, and it is referenced in `images` and `pore_pressure.plot_png`.
- [ ] Duplicate files are recorded in `file_inventory` (`copies`).

---

## 10. Environment notes

- Run Python as `python -X utf8`. PowerShell has no heredoc, so write scripts to files.
- Libraries: `pymupdf`, `PIL`, `openpyxl`, `pandas`, `pyarrow`.
- `pp_tool\ingest.py` does the bulk OCR/JSON ingestion. Options: `--archive`, `--out`, `--format json|parquet`, `--no-figures`, `--fig-dpi`.