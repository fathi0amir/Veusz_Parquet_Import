import datetime
import math
import os
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from veusz import datasets, document, qtall as qt, widgets
from veusz.dataimport.defn_plugin import ImportParamsPlugin, OperationDataImportPlugin
from veusz.plugins import DatasetDateTime, ImportPluginException, ImportPluginParams

from parquet_import import ImportPluginParquet


class ParquetImportTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.path = Path(self.tempdir.name) / "data.parquet"
        self.plugin = ImportPluginParquet()

    def write(self, columns):
        pq.write_table(pa.table(columns), self.path)

    def params(self, columns="", aserror=True, prefix="", roundlargeints=False):
        return ImportPluginParams(str(self.path), "utf-8", {
            "columns": columns, "nameprefix": prefix, "aserror": aserror,
            "roundlargeints": roundlargeints,
        })

    def test_numeric_boolean_text_nulls_and_selection(self):
        self.write({
            "number": pa.array([1, None, 3], type=pa.int64()),
            "flag": pa.array([True, None, False], type=pa.bool_()),
            "text": ["", None, "hello"],
        })
        results = self.plugin.doImport(self.params(prefix="p_"))
        self.assertEqual([d.name for d in results], ["p_number", "p_flag", "p_text"])
        self.assertEqual(results[0].data[0], 1)
        self.assertTrue(math.isnan(results[0].data[1]))
        self.assertEqual(results[1].data[0], 1)
        self.assertTrue(math.isnan(results[1].data[1]))
        self.assertEqual(results[1].data[2], 0)
        self.assertEqual(results[2].data, ["", "", "hello"])
        selected = self.plugin.doImport(self.params(columns="text, number"))
        self.assertEqual([d.name for d in selected], ["text", "number"])

    def test_pairing_enabled_and_disabled(self):
        self.write({"y": [1.0, 2.0], "y_err": [0.1, 0.2]})
        paired = self.plugin.doImport(self.params())
        self.assertEqual(len(paired), 1)
        self.assertEqual(paired[0].serr.tolist(), [0.1, 0.2])
        separate = self.plugin.doImport(self.params(aserror=False))
        self.assertEqual([d.name for d in separate], ["y", "y_err"])
        self.assertIsNone(separate[0].serr)
        error_only = self.plugin.doImport(self.params(columns="y_err"))
        self.assertEqual([d.name for d in error_only], ["y_err"])
        self.write({"y": [1.0], "y_serr": [0.3]})
        self.assertEqual(self.plugin.doImport(self.params())[0].serr.tolist(), [0.3])

    def test_ambiguous_and_non_numeric_pairs(self):
        self.write({"y": [1.0], "y_err": [0.1], "y_serr": [0.2]})
        with self.assertRaisesRegex(ImportPluginException, "both _err and _serr"):
            self.plugin.doImport(self.params())
        self.write({"y": ["label"], "y_err": [0.1]})
        self.assertEqual([d.name for d in self.plugin.doImport(self.params())], ["y", "y_err"])
        self.write({"y": [1.0], "y_err": ["bad"]})
        with self.assertRaisesRegex(ImportPluginException, "must be numeric"):
            self.plugin.doImport(self.params())
        self.write({"y": [1.0], "y_err": [0.1], "y_err_err": [0.2]})
        with self.assertRaisesRegex(ImportPluginException, "both data and an error"):
            self.plugin.doImport(self.params())

    def test_date_and_timestamps(self):
        self.write({
            "day": pa.array([datetime.date(2009, 1, 1), None], type=pa.date32()),
            "ms": pa.array([1230768000000, None], type=pa.timestamp("ms")),
            "us": pa.array([1230768001000000, None], type=pa.timestamp("us", tz="Asia/Tokyo")),
            "ns": pa.array([1230768000123456789, None], type=pa.timestamp("ns")),
        })
        results = self.plugin.doImport(self.params())
        self.assertTrue(all(isinstance(d, DatasetDateTime) for d in results))
        self.assertEqual([d.data[0] for d in results[:3]], [0, 0, 1])
        self.assertAlmostEqual(results[3].data[0], 0.123456789)
        self.assertTrue(all(math.isnan(d.data[1]) for d in results))
        self.assertIsInstance(results[2]._unlinkedVeuszDataset(), datasets.DatasetDateTime)

    def test_invalid_columns_and_unsupported_types(self):
        self.write({"x": [1], "nested": [[1, 2]]})
        with self.assertRaisesRegex(ImportPluginException, "Unknown columns: missing"):
            self.plugin.doImport(self.params(columns="missing"))
        with self.assertRaisesRegex(ImportPluginException, "duplicate names"):
            self.plugin.doImport(self.params(columns="x, x"))
        with self.assertRaisesRegex(ImportPluginException, "unsupported type"):
            self.plugin.doImport(self.params(columns="nested"))
        duplicate = pa.Table.from_arrays([pa.array([1]), pa.array([2])], names=["x", "x"])
        pq.write_table(duplicate, self.path)
        with self.assertRaisesRegex(ImportPluginException, "duplicate column names"):
            self.plugin.doImport(self.params())

    def test_large_integer_columns_adapt_individually(self):
        self.write({
            "received_at_ns": pa.array([1, 2**53 + 1, None], type=pa.int64()),
            "exact": pa.array([2**53 + 2, None, 1], type=pa.int64()),
            "unsigned": pa.array([2**64 - 1, None, 2], type=pa.uint64()),
        })
        results = self.plugin.doImport(self.params())
        self.assertIsInstance(results[0]._unlinkedVeuszDataset(), datasets.DatasetText)
        self.assertEqual(results[0].data, ["1", str(2**53 + 1), ""])
        self.assertEqual(results[1].data[0], 2**53 + 2)
        self.assertTrue(math.isnan(results[1].data[1]))
        self.assertEqual(results[2].data, [str(2**64 - 1), "", "2"])

    def test_large_integer_error_columns_are_not_silently_paired(self):
        self.write({"y": [2**53 + 1], "y_err": [1]})
        results = self.plugin.doImport(self.params())
        self.assertEqual([d.name for d in results], ["y", "y_err"])
        self.assertEqual(results[0].data, [str(2**53 + 1)])
        self.write({"y": [1], "y_err": [2**53 + 1]})
        with self.assertRaisesRegex(ImportPluginException, "cannot be used as numeric errors"):
            self.plugin.doImport(self.params())
        results = self.plugin.doImport(self.params(aserror=False))
        self.assertEqual(results[1].data, [str(2**53 + 1)])

    def test_large_nanosecond_values_can_be_imported_as_numbers(self):
        values = [1795591044087038600, 1795591044188586100,
                  1795591044288901800, None]
        self.write({"received_at_ns": pa.array(values, type=pa.int64())})
        result = self.plugin.doImport(self.params(roundlargeints=True))[0]
        self.assertIsInstance(result._unlinkedVeuszDataset(), datasets.Dataset)
        self.assertEqual(result.data[:3].tolist(), [float(v) for v in values[:3]])
        self.assertEqual(int(result.data[0]) - values[0], 120)
        self.assertTrue(math.isnan(result.data[3]))
        self.assertGreater(result.data[1], result.data[0])

    def test_rounding_option_applies_to_error_pairs(self):
        self.write({"y": [1], "y_err": [2**53 + 1]})
        result = self.plugin.doImport(self.params(roundlargeints=True))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].serr.tolist(), [float(2**53 + 1)])

    def test_numeric_option_on_linked_veusz_import(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = qt.QApplication.instance() or qt.QApplication([])
        value = 1795591044087038600
        self.write({"received_at_ns": [value]})
        doc = document.Document()
        operation = OperationDataImportPlugin(ImportParamsPlugin(
            plugin="Parquet import", filename=str(self.path),
            linked=True, roundlargeints=True,
        ))
        doc.applyOperation(operation)
        self.assertIsInstance(doc.data["received_at_ns"], datasets.Dataset)
        self.assertEqual(doc.data["received_at_ns"].data.tolist(), [float(value)])
        self.write({"received_at_ns": [value + 1_000_000]})
        names, errors = doc.reloadLinkedDatasets()
        self.assertEqual((names, errors), (["received_at_ns"], {}))
        self.assertEqual(doc.data["received_at_ns"].data.tolist(), [float(value + 1_000_000)])
        self.assertIsNotNone(app)

    def test_preview_and_corrupt_file(self):
        self.write({"x": [1, 2], "name": ["a", "b"]})
        text, okay = self.plugin.getPreview(self.params())
        self.assertTrue(okay)
        self.assertIn("Columns (2)", text)
        self.assertIn("Rows: 2", text)
        self.plugin.doImport(self.params())
        moved = self.path.with_name("moved.parquet")
        self.path.rename(moved)
        moved.rename(self.path)
        self.path.write_bytes(b"not parquet")
        text, okay = self.plugin.getPreview(self.params())
        self.assertFalse(okay)
        self.assertIn("Could not read Parquet file", text)
        with self.assertRaisesRegex(ImportPluginException, "Could not read Parquet file"):
            self.plugin.doImport(self.params())

    def test_veusz_import_and_linked_reload(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = qt.QApplication.instance() or qt.QApplication([])
        self.write({"x": [1.0, 2.0], "received_at_ns": [1, 2**53 + 1]})
        doc = document.Document()
        operation = OperationDataImportPlugin(ImportParamsPlugin(
            plugin="Parquet import", filename=str(self.path), linked=True
        ))
        doc.applyOperation(operation)
        self.assertEqual(doc.data["x"].data.tolist(), [1.0, 2.0])
        self.assertIsInstance(doc.data["received_at_ns"], datasets.DatasetText)
        self.assertEqual(doc.data["received_at_ns"].data, ["1", str(2**53 + 1)])
        self.write({"x": [3.0, 4.0], "received_at_ns": [2, 2**53 + 3]})
        names, errors = doc.reloadLinkedDatasets()
        self.assertEqual((names, errors), (["received_at_ns", "x"], {}))
        self.assertEqual(doc.data["x"].data.tolist(), [3.0, 4.0])
        self.assertEqual(doc.data["received_at_ns"].data, ["2", str(2**53 + 3)])
        self.assertIsNotNone(app)


if __name__ == "__main__":
    unittest.main()
