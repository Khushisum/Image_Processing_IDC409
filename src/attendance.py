"""Attendance CSV writer: one row per person per day, plus a separate review file for unknown faces."""
import csv
import datetime
from pathlib import Path


class AttendanceLog:
    def __init__(self, csv_path, review_path, reset=False):
        self.csv_path, self.review_path = Path(csv_path), Path(review_path)
        for path, header in ((self.csv_path, ["name", "date", "time", "confidence", "model"]),
                             (self.review_path, ["date", "time", "reason", "confidence", "note"])):
            if reset and path.exists():
                path.unlink()
            if not path.exists():
                with open(path, "w", newline="") as f:
                    csv.writer(f).writerow(header)

    def _already_marked(self, name, date):
        with open(self.csv_path, newline="") as f:
            return any(r["name"] == name and r["date"] == date for r in csv.DictReader(f))

    def mark(self, name, confidence=None, model="", now=None):
        now = now or datetime.datetime.now()
        date, time = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")
        if self._already_marked(name, date):
            return "already_marked"
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([name, date, time, confidence, model])
        return "marked"

    def flag(self, reason, confidence=None, note="", now=None):
        """Log an error case (unknown face, spoof warning...) for the teacher to verify."""
        now = now or datetime.datetime.now()
        with open(self.review_path, "a", newline="") as f:
            csv.writer(f).writerow([now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), reason, confidence, note])
