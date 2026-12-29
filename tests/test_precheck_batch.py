"""scripts/precheck_batch.py on local files: one good survey, one with another cycle only, one that is nowhere."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_end_to_end import IDS, ROOT, UPC, UPC_SLASH, _bronze, _clean_env, _tracker  # noqa: E402


def test_precheck(tmp_path):
    _bronze(tmp_path / "bronze", 1)
    _tracker(tmp_path / "tracker.xlsx")
    pd.DataFrame([{"id": "101", "upc": UPC_SLASH, "alternate_upcs": "", "nsv_zone_id": "4",
                   **{k: v for k, v in IDS.items() if k not in ("project_id", "zone_id")}}]).to_csv(tmp_path / "m.csv", index=False)
    (tmp_path / "t.env").write_text(f"TRACKER_S3={tmp_path}/tracker.xlsx\nMASTER_PROJECT_S3={tmp_path}/m.csv\n")
    (tmp_path / "b.txt").write_text(f"# x\n{UPC} B 1 1\n{UPC} B 1 7\nN_09999_01001_GJ B 1 1\n")
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "precheck_batch.py"), "b.txt", "--env-file", "t.env",
                        "--data-root", str(tmp_path / "bronze")], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env=_clean_env(tmp_path))
    good, other, none = [x for x in p.stdout.splitlines() if x.strip().startswith("b.txt")]
    assert p.returncode == 1 and "surveys 3 | ok 1 | to look at 2" in p.stdout, p.stdout + p.stderr
    assert good.endswith(" ok") and "exact" in good and "2026-01-10" in good and "L1,L2,R1" in good and "1,2,3,4" in good
    assert "tracker OTHER (Phase 1 Cycle 1)" in other and "no backup lanes" in other and "2026-01-10" in other
    assert "tracker NOT FOUND" in none and "today's date" in none and "not in the project master" in none
    assert not os.path.exists(tmp_path / "output")
