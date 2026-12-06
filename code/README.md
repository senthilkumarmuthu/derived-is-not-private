# Code

No data is included. Run every command from this `code/` folder.

## Data

- Open e-commerce 1.0 (CC0), Harvard Dataverse, doi:10.7910/DVN/YGLYDY. Put `amazon-purchases.csv` and `survey.csv` in `data/open_ecommerce/`.
- H&M Personalized Fashion Recommendations (Kaggle). Accept the competition rules, download `articles.csv.zip`, `customers.csv.zip` and `transactions_train.csv.zip`, then run:

      python prepare_hm.py <download folder> data/hm_compact
      python make_hm_departments.py <download folder> configs/departments_hm.json

The loader refuses the survey fields the study excludes (sexual orientation, race, Hispanic origin, substance use, diabetes, wheelchair use).

## Run order

Python with numpy, pandas, scikit-learn and joblib; tested with the versions in `../requirements.txt`. Output folder names below match those in `../results/`.

Main study (plan locked 2026-11-15):

    python -m gcv.feasibility configs/open_ecommerce.json                 # user and label counts only
    python -m gcv.run --config configs/open_ecommerce.json --out results/main_open_ecommerce
    python -m gcv.tables results/main_open_ecommerce
    python -m gcv.run --config configs/hm.json --out results/main_hm         # replication
    python explore_no_other.py                                            # exploratory utility check

Addendum A (allow-list curation and the agent check):

    python -m gcv.curation configs/open_ecommerce.json results/addendumA_curation
    python -m gcv.agent_check configs/open_ecommerce.json results/agent_1.5b \
        --llama <path to llama-completion> --model <Qwen2.5-1.5B-Instruct Q4_K_M .gguf>
    (repeat with the 3B and 7B models; for the 1,000-customer 7B check add --n_pos 220 --n_neg 780)

Addendum R (revision study, plan locked 2026-12-01):

    python -m gcv.revision --config configs/revision_open_ecommerce.json --out results/addendumR_open_ecommerce
    python -m gcv.revision_summary results/addendumR_open_ecommerce 1000               # 1,000 customer-level bootstrap replicates
    python -m gcv.revision_uncertainty results/addendumR_open_ecommerce
    python -m gcv.revision --config configs/revision_hm.json --out results/addendumR_hm

Exploratory and post hoc analyses (labelled as such in the paper):

    python -m gcv.revision --config configs/exploratory_eps.json --out results/exploratory_eps
    python -m gcv.revision --config configs/posthoc_mechanisms.json --out results/posthoc_mechanisms
    python -m gcv.revision --config configs/posthoc_dept_rr.json --out results/posthoc_dept_rr
    (run gcv.revision_summary and gcv.revision_uncertainty on each output folder)
    python -m gcv.checks_dec --config configs/revision_open_ecommerce.json --out results/checks_dec
    python tuned_recommenders_check.py results/checks_dec
    python direct_use_check.py results/checks_dec

Agent runs used Qwen2.5-Instruct models (1.5B, 3B, 7B), GGUF Q4_K_M, temperature 0. The 1.5B and 3B runs used llama.cpp 1.0.0-dev; the 7B runs used llama.cpp 1.1.0 (build 12774, commit 171527522).

## Files

- `gcv/`: data loaders, views and protections, measures, the main run, curation (A1), agent check (A2), the revision study and its summaries.
- `configs/`: the study settings. `synthetic_*.json` and `revision_synthetic.json` only test the pipeline. `departments_open_ecommerce.json` maps the 200 categories to 14 departments.
- `prepare_hm.py`, `make_hm_departments.py`: H&M preparation (see Data).
- `explore_no_other.py`: the exploratory utility check (not in the locked plan).
- `tuned_recommenders_check.py`, `direct_use_check.py`: post hoc checks behind the named-category utility measure.
- `tests_utility_sanity.py`: checks on synthetic data that purchase history beats popularity.

Some scripts write per-customer prediction files (`.npz`, `.npy`, `agent_log.jsonl`) next to their results. These are not included in this repository, so `gcv.revision_summary` and `gcv.revision_uncertainty` can only be rerun after rerunning the analyses.
