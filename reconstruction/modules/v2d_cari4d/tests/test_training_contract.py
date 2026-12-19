import json

import yaml
from v2d.cari4d.lib.run_training import DEFAULT_CONFIG, SOURCE_ROOT


def test_no_duplicate_or_held_out_sequences_in_training():
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    train = json.loads((SOURCE_ROOT / config["split_file"]).read_text())["train"]
    held_out = json.loads((SOURCE_ROOT / config["val_split_file"]).read_text())["test"]
    assert train and held_out
    assert len(train) == len(set(train)) == config["expected_train_sequence_count"]
    assert set(train).isdisjoint(held_out)
