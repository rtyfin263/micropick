"""Which cuboid went into which well (SLICE_PLAN §9, step 15): one row a
deposit, in `outputs/slices/deposits.csv`, kept across slices and plates
for the slices to be laid onto each other later. The well's photo is named
in its row; it is taken after the row is written (the upper camera opened
then), so a photo that failed leaves its name pointing nowhere, said in
the log."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from .. import paths

__all__ = ["Deposit", "append", "file", "read"]


@dataclass(frozen=True)
class Deposit:
    time: str
    slice: str
    slice_before: str
    slice_after: str
    cell: str
    slot: int
    plate: str
    well: str
    photo: str = ""

    @staticmethod
    def now() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")


def file() -> Path:
    return paths.outputs_dir() / "slices" / "deposits.csv"


def append(deposit: Deposit) -> Path:
    path = file()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, [f.name for f in fields(Deposit)])
        if new:
            writer.writeheader()
        writer.writerow(asdict(deposit))
    return path


def read() -> list[Deposit]:
    path = file()
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as source:
        return [Deposit(**{**row, "slot": int(row["slot"])})
                for row in csv.DictReader(source)]
