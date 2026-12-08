import pytest  # test framework

from ai_interviewer.enums import Level  # level enum
from ai_interviewer.manifest import load_manifest  # code under test

HEADER = "lesson_id,phase,lesson_no,level,topics,path,include\n"  # a valid header row


def write(tmp_path, body: str, header: str = HEADER):  # makes a CSV and lesson files
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")  # a lesson file
    (tmp_path / "b.md").write_text("# B", encoding="utf-8")  # another lesson file
    csv_file = tmp_path / "manifest.csv"  # the manifest
    csv_file.write_text(header + body, encoding="utf-8")  # save it
    return csv_file  # path to the manifest


def test_valid_manifest_loads(tmp_path):  # the normal case
    entries = load_manifest(write(tmp_path, "p1,1,1,Junior,rag; prompting,a.md,yes\n"))  # one row
    assert entries[0].level == Level.JUNIOR and entries[0].topics == ["rag", "prompting"]  # parsed
    assert entries[0].path == tmp_path / "a.md"  # relative path resolved against the CSV folder


def test_excluded_rows_are_skipped_without_file_check(tmp_path):  # include=no needs no file
    entries = load_manifest(
        write(tmp_path, "p1,1,1,junior,,a.md,yes\np2,1,2,mid,,missing.md,no\n")
    )  # second file does not exist
    assert [e.lesson_id for e in entries] == ["p1"]  # only the included lesson


def test_blank_include_means_yes(tmp_path):  # blank cell is an include
    assert len(load_manifest(write(tmp_path, "p1,1,1,junior,,a.md,\n"))) == 1  # loaded


def test_bom_and_extra_columns_ok(tmp_path):  # spreadsheet exports are messy
    csv_file = write(
        tmp_path, "p1,1,1,junior,,a.md,yes,my notes\n", header=HEADER.rstrip() + ",notes\n"
    )  # extra column
    csv_file.write_text(
        "\ufeff" + csv_file.read_text(encoding="utf-8"), encoding="utf-8"
    )  # add an Excel-style BOM
    assert len(load_manifest(csv_file)) == 1  # still loads


def test_missing_column_rejected(tmp_path):  # wrong spreadsheet shape
    with pytest.raises(ValueError, match="missing columns"):  # expect the specific message
        load_manifest(
            write(tmp_path, "p1,1,1,a.md\n", header="lesson_id,phase,lesson_no,path\n")
        )  # no level column


def test_bad_level_reports_row_number(tmp_path):  # errors point at the row
    with pytest.raises(ValueError, match="row 2"):  # first data row is row 2
        load_manifest(write(tmp_path, "p1,1,1,expert,,a.md,yes\n"))  # not a valid level


def test_duplicate_id_rejected(tmp_path):  # IDs must be unique
    with pytest.raises(ValueError, match="duplicate lesson_id"):  # expect the specific message
        load_manifest(
            write(tmp_path, "p1,1,1,junior,,a.md,yes\np1,1,2,junior,,b.md,yes\n")
        )  # same ID twice


def test_missing_file_rejected(tmp_path):  # an included lesson must exist
    with pytest.raises(ValueError, match="file not found"):  # expect the specific message
        load_manifest(write(tmp_path, "p1,1,1,junior,,nope.md,yes\n"))  # no such file


def test_all_problems_reported_together(tmp_path):  # fix everything in one go
    with pytest.raises(ValueError) as err:  # expect one error
        load_manifest(
            write(tmp_path, "p1,1,1,expert,,a.md,yes\np2,x,2,junior,,b.md,yes\n")
        )  # two bad rows
    assert "row 2" in str(err.value) and "row 3" in str(err.value)  # both listed
