# Archived: second-stage model for a narrow informal class

These scripts are kept for the record only. They are not part of the pipeline and are not run by any
other script.

In validation rounds 1 and 2 (Accra) the interpreters labelled a narrow visual definition of informal
settlement (code 3: very small roofs, very high density, irregular layout, footpath-only access and
makeshift materials, three of five holding). The maps covered much more than that class, so a
second-stage XGBoost was trained on the visual labels to map the narrow class on its own. It did not
reach useful accuracy (cross-validated F1 at most 0.63, and 0.43 to 0.56 against single interpreters)
and did not transfer to other cities. The narrow class was therefore dropped as a map product, and
informal settlements became the only mapped target. Code 3 always counts as informal settlements.

| Script | What it did |
|---|---|
| `strict_model.py` | Model selection for the second-stage model on round-1 labels. |
| `strict_maps.py` | First maps of the narrow class. |
| `strict_pooled.py` | Final second-stage model on rounds 1 and 2. |
| `strict_pooled_noctx.py` | The same without context features, for other cities. |
| `save_core_model.py` | Saved the final model. |
| `make_validation_round2.py` | Drew the round-2 sample (730 cells), stratified on the narrow-class map and its change. The round-2 labels are still used by `pipeline/validate_round2.py` and `pipeline/validate_informal.py`. |
| `predict_core_transfer.py` | Zero-shot maps of other cities: the informal settlement ensemble (now `pipeline/predict_informal_transfer.py`) and the narrow class. |

The scripts import `config.py` and the other pipeline modules; to run one, copy it into `pipeline/`.
