import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd

from app import DATA_PATH, load_or_train_model
from retrain import digest, eligible, switch, train
from train_model import split_rows


class RetrainTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = uuid4()
        self.folder = self.root / "model_runs" / str(self.run)
        self.folder.mkdir(parents=True)
        self.active = self.root / "active.joblib"
        self.candidate = self.folder / "candidate.joblib"
        bundle = load_or_train_model()
        joblib.dump(bundle, self.active)
        joblib.dump(dict(bundle, test_version=2), self.candidate)
        self.before = self.active.read_bytes()
        self.after = self.candidate.read_bytes()
        old = dict(mae=100, rmse=150, coverage=.92, radius=250)
        new = dict(old, mae=95, rmse=140)
        self.report = dict(active_sha256=digest(self.before), candidate_sha256=digest(self.after),
                           scores=dict(original_test=dict(rows=268, active=old, candidate=new),
                                       validation=dict(rows=100, active=old, candidate=new)))
        (self.folder / "report.json").write_text(json.dumps(self.report))

    def test_round_trip(self):
        switch(self.run, active=self.active)
        self.assertEqual(self.active.read_bytes(), self.after)
        switch(self.run, rollback=True, active=self.active)
        self.assertEqual(self.active.read_bytes(), self.before)

    def test_reject_changed_files(self):
        self.candidate.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Replacement"):
            switch(self.run, active=self.active)
        self.assertEqual(self.active.read_bytes(), self.before)
        self.candidate.write_bytes(self.after)
        self.active.write_bytes(self.after)
        with self.assertRaisesRegex(ValueError, "Active"):
            switch(self.run, active=self.active)

    def test_criteria(self):
        self.assertTrue(eligible(self.report))
        validation = self.report["scores"]["validation"]
        for change in [dict(mae=101), dict(rmse=149), dict(coverage=.89), dict(radius=251)]:
            validation["candidate"] = dict(validation["active"], rmse=140) | change
            self.assertFalse(eligible(self.report))
        del self.report["scores"]["validation"]
        self.assertFalse(eligible(self.report))

    def test_holdout_and_overlap(self):
        extra = self.root / "extra.csv"
        data = pd.read_csv(DATA_PATH).iloc[:1].copy()
        data["charges"] = 12345.678901
        data.to_csv(extra, index=False)
        pd.testing.assert_frame_equal(split_rows()[1], split_rows(extra_path=extra)[1])
        with self.assertRaisesRegex(ValueError, "overlap"):
            train(extra, extra)
        with self.assertRaisesRegex(ValueError, "overlap"):
            split_rows(extra_path=DATA_PATH)
