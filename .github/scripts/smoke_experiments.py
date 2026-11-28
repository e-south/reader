"""Exercise installed Reader with generated plate and flow measurements."""

import json
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import yaml
from flowio import create_fcs
from openpyxl import Workbook

from reader_workbench import open_experiment
from reader_workbench.api import read_dataframe, verify


def reader(*args: str | Path, expected: int = 0) -> str:
    command = [Path(sys.executable).with_name("reader"), *args]
    result = run(command, capture_output=True, text=True)
    assert result.returncode == expected, (command, result.returncode, result.stdout, result.stderr)
    return result.stdout


def check_plate(experiment: Path) -> None:
    reader("init", experiment, "--protocol", "plate_reader/single_reporter_screen")
    inputs = experiment / "inputs"
    plate = Workbook()
    sheet = plate.active
    sheet.title = "Assay"
    sheet.append(["Date", "2026-01-01"])
    sheet.append(["Time", "12:00:00"])
    for channel, first, second in [("OD600 B:600", 0.25, 0.5), ("RFP B:560,610", 5, 30)]:
        sheet.append([channel])
        sheet.append([])
        sheet.append([None, "Time", "A1"])
        sheet.append([None, "00:00:00", first])
        sheet.append([None, "00:30:00", second])
        sheet.append([None, "01:00:00", second])
    plate.save(inputs / "kinetics.xlsx")
    metadata = Workbook()
    metadata.active.append(["position", "type", "design_id", "treatment"])
    metadata.active.append(["A1", "SAMPLE", "example", "reference"])
    metadata.save(inputs / "metadata.xlsx")

    config_path = experiment / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["annotations"]["labels"] = {
        "treatment": {"source": "treatment", "output": "treatment_label", "values": {"reference": "Reference"}},
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    reader("run", experiment)
    plate_experiment = open_experiment(experiment)
    assert verify(plate_experiment).status == "ok"
    table = read_dataframe(plate_experiment, "sample_measurements/df").dataframe
    ratios = table.loc[table["channel"] == "RFP/OD600"].sort_values("time")
    measurements = list(ratios[["position", "time", "value"]].itertuples(index=False, name=None))
    assert measurements == [
        ("A1", 0.0, 20.0),
        ("A1", 0.5, 60.0),
        ("A1", 1.0, 60.0),
    ], measurements

    with (inputs / "kinetics.xlsx").open("ab") as handle:
        handle.write(b"changed")
    error = json.loads(reader("verify", experiment, "--format", "json", expected=1))["error"]
    assert error["code"] == "input.size_mismatch" and error["field"] == "inputs.raw", error
    assert "restore" in error["remediation"].lower(), error


def check_flow(experiment: Path) -> None:
    reader("init", experiment, "--protocol", "cytometry/flow_panel")
    channels = ["X", "Y", "Signal"]
    with (experiment / "inputs/sample.fcs").open("wb") as handle:
        create_fcs(handle, [5, 5, 2, 6, 6, 8, 20, 20, 80], channels, channels)
    (experiment / "inputs/metadata.csv").write_text("sample_id,group\nsample,reference\n")

    config_path = experiment / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["protocol"]["inputs"]["gating"].update(
        cells_enabled=True,
        cells_x_channel="X",
        cells_y_channel="Y",
        cells_x_range=[0.0, 10.0],
        cells_y_range=[0.0, 10.0],
        singlet_x_channel="X",
        singlet_y_channel="Y",
        fluorescence_channel="Signal",
        threshold_value=5.0,
    )
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    reader("run", experiment)
    flow_experiment = open_experiment(experiment)
    assert verify(flow_experiment).status == "ok"
    stats = read_dataframe(flow_experiment, "cytometry_gating/sample_stats").dataframe
    assert len(stats) == 1
    row = stats.iloc[0]
    assert (row.sample_id, row.n_total_events, row.n_cells_gate) == ("sample", 3, 2), row
    assert (row.fluor_median, row.pct_positive) == (5.0, 50.0), row


if __name__ == "__main__":
    assert find_spec("reader") is None
    assert version("reader-workbench") in reader("--version")
    for listing in ("plugins", "protocols"):
        assert json.loads(reader(listing, "--format", "json"))
    with TemporaryDirectory() as work:
        check_plate(Path(work) / "plate")
        check_flow(Path(work) / "flow")
    print("Verified plate ratios, changed-input diagnostics, and flow event statistics.")
