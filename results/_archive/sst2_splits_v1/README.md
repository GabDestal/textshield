# Archived: SST-2 manifest v1 results (superseded)

Trained on the v1 SST-2 splits: train = 90% of GLUE train, val = 10% carve-out of the
phrase-level GLUE train, test = GLUE validation (872). Superseded by manifest v2 (train = full
GLUE train, val = GLUE validation, test = labelled sentence-level test, 1,821).

Kept for the report: the phrase-level val inflated validation accuracy by ~10 pp over test and
pushed selection toward memorisation (TF-IDF C at the grid edge, BiLSTM never early-stopping).
Not comparable with current results (different test set).
