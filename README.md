<div align="center">

<img src="assets/logo.svg" alt="Pore pressure and fracture gradient analysis logo" width="160" height="160">

# pore-pressure-fracture-gradient-analysis
**FORCE VibeCoding Hackathon 2026**

![Event](https://img.shields.io/badge/event-FORCE%20VibeCoding%20Hackathon%202026-16324F)
![Python](https://img.shields.io/badge/python-3-2EC4B6)
![License](https://img.shields.io/github/license/hackathon-purple-fish-15/pore-pressure-fracture-gradient-analysis?color=F4A259)

[Team](#team) | [Objective](#objective) | [Running the conversion tools](#running-the-conversion-tools)

</div>

---

## Team

**Team members:**

- Stefan-Catalin Craciun - Equinor ASA, "SME" The one with the problem
- Aashish Karki - Gokstad Akademiet - "Agentic Programmer"
- Victor Escobar - Equinor ASA - "Agentic Programmer"
- Ashley Russell - Equinor ASA - "Risk management, responsible AI"

---

## Objective

**Objective:**

Pore pressure prognosis is a key subsurface task that happens prior to the drilling of a well.  The pore pressure prognosis provides the safe drilling window, mud weights, and the expected fracture gradient.  This in result determines capital expenditures on mud and completions design (casing shoes, blow out preventors, etc).  While the current process is well-accepted in operator workflows, we continue to have incidents as a result of not correcting predicting the safe drilling window.  These incidents include kicks, mud losses, and can in some cases be severe resulting in loss of well control, pumping of seawater, or well abandonment.  In the worst case scenario failure to control the well can result in damage to drilling rig, environment, and harm to people.  Due to this worst case scenario, a fully automated pore pressure prediction is not advised, and we aim in this hackathon to provide extreme transparency in any data or agentic decision making.

We aim to challenge the existing process where a singular reference well, and its associated data, often closely spatially located, plus the geoscientists personal biases and opinions, is used to create the pore pressure prognosis.  In this hackathon we will attempt to use vibe coding and agentic capabilities to include more data from regional understanding, providing 1) transparent and easy to identify sources of information, either from reports or from previous well data acquisition, 2) Use this data to create uncertainty span on the fracture gradient, and pore pressure gradient.  3) Flag areas of high uncertainty and transparently say why that uncertainty is present, for example data quality.

---

## Running the conversion tools

The extracted well JSON files are in `extracted_data/`.

From the repository root, run the conversion for all wells with:

```bash
python -X utf8 tools/run_all.py
```

The tools add converted depth, mud-weight, pressure-gradient, and pressure values while preserving the original fields. Results are written to `converted_output/`.

To convert one well only, pass its filename (without `.json`):

```bash
python -X utf8 tools/calc_well.py 30_7-1
```
