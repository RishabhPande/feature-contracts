"""The default dataset's feature names must stay aligned with its values."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fcontracts import data


class DefaultCsvTests(unittest.TestCase):
    def load_fixture(self, *, alias=False, extras=False, missing=None,
                     label="default.payment.next.month", decoy=False):
        features = {name: i + 10 for i, name in enumerate(data.DEFAULT_COLS)}
        if alias:
            features['PAY_1'] = features.pop('PAY_0')
        if missing:
            del features[missing]
        if extras:
            features['unused_source_column'] = 9999
        row = {'ID': 55, label: 1, **features}
        if decoy:
            row['default_score_estimate'] = 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, 'DATA', tmp):
            with (Path(tmp) / 'UCI_Credit_Card.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(reversed(row)))
                writer.writeheader()
                writer.writerow(row)
            return data.load_default()

    def test_reordered_csv_preserves_values_and_lineage(self):
        X, y, groups, cols = self.load_fixture(alias=True, extras=True)
        self.assertEqual(cols, data.DEFAULT_COLS)
        np.testing.assert_array_equal(X[0], np.arange(10, 10 + len(cols)))
        np.testing.assert_array_equal(y, [1])
        self.assertEqual([cols[i] for i in groups[1]][:2], ['PAY_0', 'PAY_2'])

    def test_missing_column_is_not_replaced_by_an_extra(self):
        with self.assertRaisesRegex(KeyError, 'BILL_AMT3'):
            self.load_fixture(extras=True, missing='BILL_AMT3')

    def test_label_ignores_unrelated_default_named_column(self):
        _, y, _, _ = self.load_fixture(decoy=True)
        np.testing.assert_array_equal(y, [1])

    def test_csv_label_aliases_are_supported(self):
        for label in ('default payment next month', 'default_payment_next_month', 'default', 'Y'):
            with self.subTest(label=label):
                _, y, _, _ = self.load_fixture(label=label, decoy=True)
                np.testing.assert_array_equal(y, [1])
