# Derived Is Not Private

Code, aggregate results and analysis plans for:

> Muthu SK. Derived Is Not Private: Leakage and Personalization of Customer Views Shared with Shopping Agents. Manuscript, 2026.

## How to cite

If you use the code, the results or the analysis plans, please cite:

> Muthu, S. K. (2026). *Derived Is Not Private: code, aggregate results and analysis plans* [Computer software and data]. Zenodo. https://doi.org/10.5281/zenodo.24900638

This DOI always points to the latest version. The exact version supporting the manuscript is v1.0.0, https://doi.org/10.5281/zenodo.24900639. Please also cite the paper; its reference will be added here once it is published. GitHub's "Cite this repository" button gives the same citation (from `CITATION.cff`).

Code is MIT licensed; aggregate results, the analysis plans and documentation are CC BY 4.0, which requires attribution (see `LICENSE`).

The study measures how well an attacker can infer five customer traits (age 45 and over, income $75,000 and over, household of 3 or more, gender, a recent child) from views of a customer's purchase history that a merchant might share with a shopping agent, and how much personalization each view keeps. Views range from full category affinity to the top 10 categories and the top 3 departments, with randomized response, noise addition and k-anonymity as protections. It uses 1.85 million Amazon.com purchases from 5,027 surveyed US customers, with a replication on H&M data.

## Contents

- `Analysis_plans_and_deviation_logs.pdf`: the main study plan (locked 2026-11-15), Addendum A, Addendum R (locked 2026-12-01) and the dated logs of every deviation. The plans were locked internally and not deposited in a public registry before this repository; the PDF states the order of events.
- `code/`: data loaders, views and protections, measures, the agent check and the revision study. See `code/README.md` for data locations and run order.
- `results/`: aggregate results only.
  - `main_open_ecommerce/`, `main_hm/`: main study (Table 4 of the paper) and its H&M replication; `exploratory_no_other.csv` is the exploratory utility check.
  - `addendumA_curation/`: allow-list curation (Addendum A1).
  - `agent_1.5b/`, `agent_3b/`, `agent_7b/`, `agent_7b_1000/`: agent checks (Addendum A2 and its extensions; Tables S12 and S12b).
  - `addendumR_open_ecommerce/`, `addendumR_hm/`: the revision study and its H&M replication (Table 5, Tables S6 to S10 and S15).
  - `exploratory_eps/`: exploratory privacy settings (Table S11).
  - `posthoc_mechanisms/`, `posthoc_dept_rr/`: post hoc protections with a per-customer guarantee (Tables S13 and S13b).
  - `checks_dec/`: post hoc checks: own-top baseline, label budget and the named-category utility measure (Tables S14a and S14b).
  - In each revision folder: `points.csv` (mean and spread over runs per view, measure and model), `intervals.csv` (customer-level bootstrap 95% intervals), `frontier.csv`, `verdicts.csv`, `verdicts_uncertainty.csv` where computed, `config.json` (settings as run) and `parts/` (one summary file per split and seed).
- `requirements.txt`: Python package versions.

## Acknowledgment

The author used Claude (Anthropic) to write and run the analysis and experiment code and to draft and copy-edit the documentation. The author set the research question and design, approved each analysis plan before the corresponding analysis ran on real data, ran the experiments, checked the reported results against the run outputs, and takes full responsibility for the content.

## Data

No raw or customer-level data are included. Both datasets are public and must be obtained from their sources:

- Open e-commerce 1.0, Harvard Dataverse, doi:10.7910/DVN/YGLYDY (CC0)
- H&M Personalized Fashion Recommendations, Kaggle (https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations); available to anyone who accepts the competition rules, which do not permit redistribution. The H&M department map is therefore not included; `code/make_hm_departments.py` rebuilds it.

## Licence

Code: MIT. Results and documentation: CC BY 4.0.
