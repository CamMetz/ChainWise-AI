# Independent test sets

Used only for the final evaluation (never for training, validation or model selection).

| File | Items | Source |
|---|---|---|
| independent_test_set.csv | 75 + 5 out-of-scope | Generated with Claude (a different AI from the ChatGPT training data). Used to evaluate V3. Its error patterns were then shared, so V4 is test-informed on this set. |
| independent_test_set_2.csv | 75 + 5 out-of-scope | Generated with Claude. Never shared with the model developer. Used for the V3 vs V4 comparison. |

Columns: id, text, label, difficulty (easy / hard / ambiguous / out_of_scope), alt_label (second acceptable label for ambiguous items), expected_risk (High / Medium / Low).
Results: notebooks/evaluation.ipynb (test set 1) and notebooks/evaluation_v3_v4.ipynb (test set 2).
