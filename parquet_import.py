"""
Veusz import plugin: read columnar data from Apache Parquet files.

Install:
  1. Save this file somewhere permanent, e.g. ~/.veusz/plugins/parquet_import.py
  2. In Veusz: Edit -> Preferences -> Plugins tab -> Add, point it at this file.
     Restart Veusz to load it. Alternatively, start Veusz 4.2 with:
         veusz --veusz-plugin=/path/to/parquet_import.py
  3. Requires pyarrow and pandas in the Python environment Veusz runs in.
     For a pip-managed environment: pip install pyarrow pandas

In Veusz 4.2, select the "Parquet import" tab, or choose "Parquet import"
from the Plugins tab. Import selected columns, or all columns if left blank.
Numeric and boolean nulls become NaN; text nulls become empty strings, which
cannot be distinguished from original empty strings. Dates and timestamps
become Veusz date/time datasets; timezone-aware timestamps are converted to
UTC. If any integer in a column cannot be represented exactly as float64,
the whole column is imported as text to preserve its values. Text datasets
cannot be plotted as numeric data. Enable "Import large integers as numbers"
to plot these columns instead; float64 conversion may round their values.
Unsupported types are rejected.
With error pairing enabled, a numeric column's _err or _serr column becomes
its symmetric error; two matching error columns are an error. An error column
requiring text cannot be paired; disable pairing to import it separately.

Veusz plugin guide: https://github.com/veusz/veusz/wiki/ImportPlugins
"""

from veusz.plugins import (
    DatasetDateTime, ImportDataset1D, ImportDatasetText, ImportFieldCheck,
    ImportFieldText, ImportPlugin, ImportPluginException, importpluginregistry,
)
from veusz.utils import datetimeToFloat

from datetime import datetime


def _parquet_file(filename):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportPluginException(
            "Parquet import requires pyarrow in Veusz's Python environment"
        ) from exc
    try:
        return pq.ParquetFile(filename)
    except (OSError, ValueError, pa.ArrowException) as exc:
        raise ImportPluginException("Could not read Parquet file: %s" % exc) from exc


def _numeric(column):
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportPluginException(
            "Parquet import requires pandas in Veusz's Python environment"
        ) from exc
    return pd.Series(column.to_pylist(), dtype="float64").to_numpy()


def _is_numeric(arrow_type):
    import pyarrow as pa
    return (
        pa.types.is_boolean(arrow_type) or pa.types.is_integer(arrow_type)
        or pa.types.is_floating(arrow_type)
    )


def _datetime_values(column, arrow_type):
    import pyarrow as pa
    import pyarrow.compute as pc

    if pa.types.is_date32(arrow_type):
        scale = 86400
        values = pc.cast(column, pa.int32()).to_pylist()
        epoch_days = int(-datetimeToFloat(datetime(1970, 1, 1))) // scale
        return [(value - epoch_days) * scale if value is not None else float("nan")
                for value in values]
    units = {"s": 1, "ms": 1000, "us": 1000000, "ns": 1000000000}
    scale = 1000 if pa.types.is_date64(arrow_type) else units[arrow_type.unit]
    epoch = int(-datetimeToFloat(datetime(1970, 1, 1))) * scale
    values = pc.cast(column, pa.int64()).to_pylist()
    return [(value - epoch) / scale if value is not None else float("nan")
            for value in values]


class ImportPluginParquet(ImportPlugin):
    """Import columns from an Apache Parquet file."""

    name = "Parquet import"
    author = "Amir"
    description = "Import columnar data from Apache Parquet (.parquet) files"

    # Gets the plugin its own tab in the import dialog
    promote_tab = "Parquet"

    # Auto-select this plugin when the user picks a file with these extensions
    file_extensions = {".parquet", ".pq"}

    def __init__(self):
        ImportPlugin.__init__(self)
        self.fields = [
            ImportFieldText(
                "columns",
                descr="Columns to import (comma separated, blank = all)",
                default=""
            ),
            ImportFieldText(
                "nameprefix",
                descr="Prefix to add to dataset names (optional)",
                default=""
            ),
            ImportFieldCheck(
                "aserror",
                descr="Treat columns ending _err/_serr as symmetric errors",
                default=True
            ),
            ImportFieldCheck(
                "roundlargeints",
                descr="Import large integers as numbers (may lose precision)",
                default=False
            ),
        ]

    def getPreview(self, params):
        """Show column names + row/col counts in the import dialog preview pane."""
        try:
            with _parquet_file(params.filename) as parquet:
                names = parquet.schema_arrow.names
                text = "Columns (%s):\n\n" % len(names) + "\n".join(names)
                text += "\n\nRows: %s" % parquet.metadata.num_rows
            return (text, True)
        except ImportPluginException as exc:
            return (str(exc), False)

    def doImport(self, params):
        """Return Veusz datasets for the selected Parquet columns."""
        with _parquet_file(params.filename) as parquet:
            import pyarrow as pa
            schema = parquet.schema_arrow
            if len(set(schema.names)) != len(schema.names):
                raise ImportPluginException("Parquet files with duplicate column names are not supported")
            wanted = [c.strip() for c in params.field_results["columns"].split(",") if c.strip()]
            colnames = wanted if wanted else schema.names
            if len(set(colnames)) != len(colnames):
                raise ImportPluginException("The selected columns contain duplicate names")
            missing = [name for name in colnames if name not in schema.names]
            if missing:
                raise ImportPluginException("Unknown columns: %s" % ", ".join(missing))
            prefix = params.field_results["nameprefix"] or ""
            try:
                table = parquet.read(columns=colnames)
            except (OSError, ValueError, pa.ArrowException) as exc:
                raise ImportPluginException("Could not read Parquet columns: %s" % exc) from exc

        text_integers = set()
        if not params.field_results["roundlargeints"]:
            text_integers = {
                name for name in colnames
                if pa.types.is_integer(schema.field(name).type)
                and any(value is not None and int(float(value)) != value
                        for value in table.column(name).to_pylist())
            }
        pairs = {}
        if params.field_results["aserror"]:
            for name in colnames:
                if name in text_integers or not _is_numeric(schema.field(name).type):
                    continue
                errors = [name + suffix for suffix in ("_err", "_serr")
                          if name + suffix in colnames]
                if len(errors) > 1:
                    raise ImportPluginException("Column '%s' has both _err and _serr columns" % name)
                if errors:
                    if not _is_numeric(schema.field(errors[0]).type):
                        raise ImportPluginException("Error column '%s' must be numeric" % errors[0])
                    if errors[0] in text_integers:
                        raise ImportPluginException(
                            "Column '%s' cannot be used as numeric errors without losing precision; "
                            "disable error pairing to import it as text" % errors[0]
                        )
                    pairs[name] = errors[0]
            if set(pairs) & set(pairs.values()):
                raise ImportPluginException("A column cannot be both data and an error column")

        results = []
        for col in colnames:
            if col in pairs.values():
                continue
            arrow_type = schema.field(col).type
            column = table.column(col)
            name = prefix + col
            if col in text_integers:
                results.append(ImportDatasetText(
                    name, [str(value) if value is not None else "" for value in column.to_pylist()]
                ))
            elif _is_numeric(arrow_type):
                error_name = pairs.get(col)
                serr = _numeric(table.column(error_name)) if error_name else None
                results.append(
                    ImportDataset1D(name, data=_numeric(column), serr=serr)
                )
            elif pa.types.is_date(arrow_type) or pa.types.is_timestamp(arrow_type):
                results.append(DatasetDateTime(name, _datetime_values(column, arrow_type)))
            elif pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
                results.append(
                    ImportDatasetText(name, data=[value if value is not None else ""
                                                  for value in column.to_pylist()])
                )
            else:
                raise ImportPluginException("Column '%s' has unsupported type %s" % (col, arrow_type))
        return results


importpluginregistry.append(ImportPluginParquet)
