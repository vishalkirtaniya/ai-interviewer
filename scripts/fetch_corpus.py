import argparse  # command-line options
import csv  # writes the manifest
import http.client  # error type raised when a download is cut off halfway
import re  # pattern matching for links and labels
import time  # polite pause between downloads
import urllib.error  # network error types
import urllib.request  # downloads files
from pathlib import Path  # file paths

import openpyxl  # reads the spreadsheet, including the hidden link behind "Open on GitHub"

GITHUB_URL = re.compile(
    r"^https://github\.com/([^/]+)/([^/]+)/(?:blob|tree)/([^/]+)/(.+?)/?$"
)  # owner, repo, branch, path
LESSON_DIR = re.compile(
    r"^phases/(\d+)-[^/]+/(\d+)-[^/]+$"
)  # phases/11-llm-engineering/01-prompt-engineering
LABEL = re.compile(
    r"Phase\s+\d+\s+L\d+\s*-\s*(.+)", re.IGNORECASE
)  # "Phase 11 L01 - Prompt Engineering"
NETWORK_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    ConnectionError,
)  # everything a flaky connection can raise


def fetch_text(url: str, tries: int = 4) -> str:  # download one file with retries
    last: Exception | None = None  # the last error seen
    for attempt in range(tries):  # try several times
        try:  # one attempt
            req = urllib.request.Request(
                url, headers={"User-Agent": "ai-interviewer-fetch"}
            )  # GitHub likes a user agent
            with urllib.request.urlopen(req, timeout=60) as resp:  # send it
                return resp.read().decode("utf-8")  # the whole body as text
        except urllib.error.HTTPError as exc:  # the server answered with an error code
            if exc.code == 404:  # the file is not there
                raise FileNotFoundError(url) from exc  # retrying will not help
            last = exc  # other codes may be temporary
        except NETWORK_ERRORS as exc:  # dropped connection, timeout, cut-off download
            last = exc  # remember it
        time.sleep(2 * (attempt + 1))  # wait longer after each failure
    raise RuntimeError(f"failed after {tries} attempts: {last}")  # give up on this file


def read_sheet(
    xlsx: Path, sheet_name: str
) -> tuple[list[dict], list[str]]:  # lessons with links, and rows skipped
    wb = openpyxl.load_workbook(xlsx)  # open the workbook (keeps hyperlinks)
    ws = wb[sheet_name]  # the study plan tab
    header = [str(c.value or "").strip() for c in ws[1]]  # column names
    col = {name: i + 1 for i, name in enumerate(header)}  # name -> column number
    for needed in ("Day", "Topic", "Repo lesson", "GitHub link"):  # these columns must exist
        if needed not in col:  # wrong sheet or renamed column
            raise SystemExit(
                f"column '{needed}' not found in sheet '{sheet_name}'. Found: {header}"
            )  # clear message
    rows: list[dict] = []  # rows that carry a lesson link
    skipped: list[str] = []  # everything else
    for r in range(2, ws.max_row + 1):  # one spreadsheet row per study day
        day = ws.cell(r, col["Day"]).value  # day number
        day = (
            int(day) if isinstance(day, float) and day.is_integer() else day
        )  # show 20 instead of 20.0
        label = str(ws.cell(r, col["Repo lesson"]).value or "").strip()  # the lesson label
        if not label and day is None:  # a completely empty row
            continue  # ignore it
        cell = ws.cell(r, col["GitHub link"])  # the cell holding "Open on GitHub"
        url = (
            cell.hyperlink.target if cell.hyperlink and cell.hyperlink.target else ""
        )  # the real URL behind the text
        match = GITHUB_URL.match(url)  # is it a GitHub file or folder link?
        if not match or not LESSON_DIR.match(match.group(4)):  # no link, or not a lesson folder
            skipped.append(
                f"day {day}: {label or '(empty)'}" + ("" if url else " (no link)")
            )  # note why
            continue  # next row
        title = (
            LABEL.match(label).group(1).strip() if LABEL.match(label) else label
        )  # the part after the dash
        rows.append(
            {
                "day": day,
                "owner": match.group(1),
                "repo": match.group(2),
                "branch": match.group(3),
                "path": match.group(4),
                "title": title,
                "topic": str(ws.cell(r, col["Topic"]).value or ""),
            }
        )  # keep what we need
    return rows, skipped  # done


def main() -> None:  # entry point
    ap = argparse.ArgumentParser(
        description="Download the lessons linked in your spreadsheet and write manifest.csv"
    )  # describe the tool
    ap.add_argument(
        "xlsx", type=Path, help="the .xlsx study plan (a CSV export loses the links)"
    )  # input workbook
    ap.add_argument("--sheet", default="Daily Plan")  # tab name
    ap.add_argument("--data-dir", type=Path, default=Path("data"))  # where manifest and corpus go
    ap.add_argument(
        "--level", default="junior", choices=["junior", "mid", "senior"]
    )  # default level for every lesson
    ap.add_argument("--force", action="store_true")  # re-download files that already exist
    ap.add_argument("--delay", type=float, default=0.3)  # seconds between downloads
    args = ap.parse_args()  # read the options

    rows, skipped = read_sheet(args.xlsx, args.sheet)  # lessons and skipped rows
    print(f"found {len(rows)} lesson links in the sheet")  # sanity check

    lessons: dict[str, dict] = {}  # lesson_id -> info (first occurrence wins)
    for r in rows:  # walk the lesson rows
        m = LESSON_DIR.match(r["path"])  # phase and lesson numbers come from the path
        lesson_id = f"p{int(m.group(1)):02d}-{int(m.group(2)):02d}"  # e.g. p11-01
        topics = [
            t.strip().lower() for t in re.split(r"[,;]", r["topic"]) if t.strip()
        ]  # sheet topic words
        if lesson_id in lessons:  # a lesson studied on two different days
            merged = lessons[lesson_id]["topics"]  # existing topics
            merged += [t for t in topics if t not in merged]  # add new ones without repeats
            continue  # keep the first row
        raw = f"https://raw.githubusercontent.com/{r['owner']}/{r['repo']}/{r['branch']}/{r['path']}/docs/en.md"  # the link plus /docs/en.md
        lessons[lesson_id] = {
            "phase": int(m.group(1)),
            "lesson_no": int(m.group(2)),
            "topics": topics,
            "url": raw,
            "title": r["title"],
        }  # store it

    corpus_dir = args.data_dir / "corpus"  # downloaded files go here
    manifest_rows: list[dict] = []  # manifest content
    failed: list[str] = []  # downloads that failed
    for lesson_id, info in lessons.items():  # download each lesson
        dest = corpus_dir / lesson_id / "en.md"  # local path
        if dest.exists() and not args.force:  # already have it
            status = "kept"  # no download
        else:  # fetch it
            try:  # one download
                body = fetch_text(info["url"])  # get the text
                if not body.lstrip().startswith("#"):  # a lesson starts with a title line
                    raise RuntimeError("file does not look like a lesson")  # reject odd content
                dest.parent.mkdir(parents=True, exist_ok=True)  # create the folder
                dest.write_text(body, encoding="utf-8")  # save it
                status = "downloaded"  # done
                time.sleep(args.delay)  # be polite to GitHub
            except (RuntimeError, FileNotFoundError) as exc:  # failed
                failed.append(f"{lesson_id}: {exc}")  # note it
                continue  # not in the manifest
        print(f"{status:<10} {lesson_id}  {info['title']}")  # progress line
        manifest_rows.append(
            {  # one manifest row
                "lesson_id": lesson_id,
                "phase": info["phase"],
                "lesson_no": info["lesson_no"],
                "level": args.level,
                "topics": ";".join(info["topics"]),
                "path": dest.relative_to(args.data_dir).as_posix(),
                "include": "yes",
                "title": info["title"],  # extra column, ignored by the manifest loader
            }
        )

    args.data_dir.mkdir(parents=True, exist_ok=True)  # make sure the folder exists
    manifest_path = args.data_dir / "manifest.csv"  # where the manifest goes
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:  # write it
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "lesson_id",
                "phase",
                "lesson_no",
                "level",
                "topics",
                "path",
                "include",
                "title",
            ],
        )  # columns
        writer.writeheader()  # header row
        writer.writerows(manifest_rows)  # all lessons

    print(
        f"\nmanifest: {manifest_path} ({len(manifest_rows)} lessons, level={args.level})"
    )  # summary
    print(f"skipped {len(skipped)} sheet rows that are not lesson links:")  # what was skipped
    for item in skipped:  # list them
        print(f"  - {item}")  # one per line
    if failed:  # report failures last
        print(
            f"\n{len(failed)} downloads FAILED (run the script again; finished files are kept):"
        )  # heading
        for item in failed:  # list them
            print(f"  - {item}")  # one per line


if __name__ == "__main__":  # run when executed directly
    main()  # start
