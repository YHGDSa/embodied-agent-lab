# Official ACT evaluation evidence

This directory contains the recorded FP32/FP16 closed-loop results, per-step traces, resource samples,
warm microbenchmark outputs, paced probe and the retained invalid 300-step protocol run.
No experiments were rerun for this upload. The valid baseline uses the official 400-step limit.

The 207 MB third-party checkpoint, dependency wheels/install logs and internal review conversations are not included.
The exact checkpoint repository and revision are recorded in `checkpoint_source.json`.
`scripts/new_m2_fetch.py` retrieves only that approved checkpoint; it does not train a policy.
The retained reports and metadata describing local checkpoint files do not imply those weights are bundled here.
