"""
The HW3 configs: each validates against the brief's config schema, the three
cluster configs (configs/hw3/<set>.toml) differ only in [scan] and [run] id,
and each [scan] equals the staff block in configs/hw3/scan/<set>.toml.

    env/bin/python -m unittest agent/tests/test_hw3_configs.py -v
"""

import json
import tomllib
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"
QUERY_SETS = ("dev", "heldout-a", "heldout-b")
SCHEMA = json.loads((REPO_ROOT / "agent" / "schemas" / "hw3" / "config.schema.json").read_text())


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


class Configs(unittest.TestCase):
    def test_every_config_validates(self):
        paths = [CONFIGS / "hw3.toml"] + [CONFIGS / "hw3" / f"{s}.toml" for s in QUERY_SETS]
        for path in paths:
            with self.subTest(path=path.name):
                errors = [e.message for e in Draft202012Validator(SCHEMA).iter_errors(load(path))]
                self.assertEqual(errors, [])

    def test_scan_is_the_staff_block(self):
        for s in QUERY_SETS:
            with self.subTest(query_set=s):
                self.assertEqual(load(CONFIGS / "hw3" / f"{s}.toml")["scan"],
                                 load(CONFIGS / "hw3" / "scan" / f"{s}.toml")["scan"])

    def test_cluster_configs_differ_only_in_scan_and_run_id(self):
        def rest(s):
            config = load(CONFIGS / "hw3" / f"{s}.toml")
            del config["scan"]
            del config["run"]["id"]
            return config
        first = rest(QUERY_SETS[0])
        for s in QUERY_SETS[1:]:
            with self.subTest(query_set=s):
                self.assertEqual(rest(s), first)

    def test_run_id_is_the_start_run_placeholder(self):
        # k8s/run/start-run.sh replaces exactly this line.
        for s in QUERY_SETS:
            with self.subTest(query_set=s):
                lines = (CONFIGS / "hw3" / f"{s}.toml").read_text().splitlines()
                self.assertEqual([l for l in lines if l.startswith("id = ")], ['id = "set-by-start-run"'])


if __name__ == "__main__":
    unittest.main()
