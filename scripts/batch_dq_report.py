#!/usr/bin/env python3
"""
One CSV row per survey of one or more batch files: job status, parquets in Silver, DQ checks passed / failed and an
explanation of every issue. Reads only (Silver run logs, DQ report, parquet listing; Bronze listing for incomplete
surveys). Nothing is written to S3.

For each survey (a batch line 'UPC ZONE PHASE CYCLE') it reads, under
    {SILVER_S3_ROOT}/Zone=<Z>/Phase=<P>/Cycle=<C>/UPC=<UPC>/
        dlm_kpi_new/*.parquet          tables there (a file older than the latest run is reported as left over)
        dlm_logs/run_summary.csv       latest run: status, DQ counts, error
        dlm_logs/dq_report.csv         every FAIL / WARN check
        dlm_logs/run_<time>.log        WARNING / ERROR lines of the latest run
and the batch summaries logs/<batch>_<time>_summary.txt next to this repo (job SUCCESS / FAIL / INTERRUPTED / NOT RUN).
When a survey has fewer than 18 parquets, Bronze is listed too (backup lane files, D1 files) to say why.

Usage (repo root, on the EC2 that runs the pipeline):
    python3 scripts/batch_dq_report.py batches/batch_1229_1.txt batches/batch_1229_2.txt batches/batch_1229_3.txt
    python3 scripts/batch_dq_report.py batches/batch_1229_*.txt --out logs/dq_1229.csv
    python3 scripts/batch_dq_report.py batches/batch_1229_*.txt --no-bronze      (faster, no Bronze listing)
"""

import argparse
import csv
import glob
import io
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import parse_env_file, normalize_upc  # noqa: E402
from config.table_schema import SILVER_TABLES  # noqa: E402

EXPECTED_TABLES = [t for t in SILVER_TABLES if t != "dlm_validation_results"]          # the 18 parquets
COLUMNS = ["zone", "phase", "cycle", "upc", "status", "tables", "18 parquets", "dq_fail", "error", "status",
           "fail_count", "Issue explanation",
           "dq_pass", "dq_warn", "dq_skip", "dq_total", "run_finished", "batch", "silver_path"]
NOT_FOUND = {"404", "NoSuchKey", "NotFound"}
BACKUP_KINDS = {"_roughness_iri.parquet": "Roughness", "_rutting.parquet": "Rutting", "_cracking.parquet": "Cracking",
                "_raveling.parquet": "Raveling", "_patching.parquet": "Patching"}


# ---------------------------------------------------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------------------------------------------------
def parse_line(line):
    """Same rule as main.parse_batch_entry: 'UPC ZONE PHASE CYCLE' or 'ZONE PHASE CYCLE UPC'."""
    p = line.split()
    if len(p) < 4:
        return None
    if "_" in p[0] or "/" in p[0]:
        return normalize_upc(p[0]), p[1], str(p[2]), str(p[3])
    return normalize_upc(p[3]), p[0], str(p[1]), str(p[2])


def read_batches(files):
    surveys = []
    for f in files:
        for raw in open(f, encoding="utf-8"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parsed = parse_line(line)
            if parsed:
                upc, zone, phase, cycle = parsed
                surveys.append({"batch": Path(f).stem, "entry": line, "upc": upc, "zone": zone, "phase": phase,
                                "cycle": cycle})
    return surveys


def batch_job_status(batch_files):
    """(upc, phase, cycle) -> (status, error) from the latest logs/<batch>_<time>_summary.txt of every batch."""
    out = {}
    for f in batch_files:
        found = sorted(glob.glob(str(ROOT / "logs" / f"{Path(f).stem}_*_summary.txt")))
        if not found:
            continue
        lines = open(found[-1], encoding="utf-8", errors="replace").read().splitlines()
        cur = None
        for ln in lines:
            m = re.match(r"^(SUCCESS|FAIL|INTERRUPTED|NOT RUN)\s+(.*)$", ln)
            if m:
                parsed = parse_line(m.group(2))
                cur = (parsed[0], parsed[2], parsed[3]) if parsed else None
                if cur:
                    out[cur] = [m.group(1), ""]
            elif cur and ln.strip() and out[cur][0] in ("FAIL", "INTERRUPTED"):
                out[cur][1] = ln.strip()               # keeps the last traceback line = the error
    return {k: tuple(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# S3
# ---------------------------------------------------------------------------------------------------------------------
class S3:
    def __init__(self, region):
        self.c = boto3.client("s3", region_name=region, config=Config(retries={"max_attempts": 8, "mode": "standard"}))

    @staticmethod
    def split(url):
        b, _, k = url[len("s3://"):].partition("/")
        return b, k

    def text(self, url):
        b, k = self.split(url)
        try:
            return self.c.get_object(Bucket=b, Key=k)["Body"].read().decode("utf-8", errors="replace")
        except ClientError as e:
            if e.response.get("Error", {}).get("Code", "") in NOT_FOUND or \
                    e.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                return None
            raise

    def objects(self, url):
        """[(name relative to url, LastModified)] of every object below url."""
        b, prefix = self.split(url.rstrip("/") + "/")
        out = []
        for page in self.c.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=prefix):
            for o in page.get("Contents", []):
                out.append((o["Key"][len(prefix):], o["LastModified"]))
        return out


# ---------------------------------------------------------------------------------------------------------------------
# one survey
# ---------------------------------------------------------------------------------------------------------------------
def explain_check(row):
    sec, chk, scope = row.get("section", ""), row.get("check", ""), row.get("scope", "")
    detail = (row.get("detail") or "").strip()
    if chk == "table written with rows" and detail.startswith("0 rows"):
        return (f"Table '{scope}' is empty (0 rows). The Bronze source data for '{scope}' is missing or has no valid rows. "
                f"Fix: Check the Bronze input file and re-run.")
    if chk == "master_chainage empty":
        return ("Table 'master_chainage' (master_chainage) is completely empty. Without road chainage and GPS coordinates, "
                "Silver tables cannot be built. Fix: Add valid chainage and GPS (lat/long) data to Bronze and re-run.")
    if chk == "lane table built" and "no rows" in detail:
        return f"Table '{scope}' has no rows (no lane-wise 1000m aggregate for this defect)."
    return (f"{sec} check '{chk}' on '{scope}': {row.get('failed', '')} of {row.get('checked', '')} failed"
            + (f" - {detail}" if detail else "") + ".")


def log_warnings(text, limit=10):
    """Distinct WARNING / ERROR messages of a run log (timestamps dropped, DQ summary line left out)."""
    seen, out = set(), []
    for ln in (text or "").splitlines():
        m = re.search(r"\[(WARNING|ERROR)\]\s*\[[^\]]*\]\s*(.*)$", ln)
        if not m or m.group(2).startswith("DQ: "):
            continue
        msg = m.group(2).strip()[:250]
        key = re.sub(r"\d+", "#", msg)
        if key not in seen:
            seen.add(key)
            out.append(f"{m.group(1)}: {msg}")
        if len(out) >= limit:
            break
    return out


def bronze_inspection(s3, env_file, zone, phase, cycle, upc):
    """Backup lane files and D1 files of the survey (the same paths the pipeline resolves)."""
    from argparse import Namespace
    from config.settings import PipelineSettings
    from src.common.fs_utils import list_dir, read_parquet_df
    notes = []
    st = PipelineSettings.from_cli(Namespace(zone=zone, phase=phase, cycle=cycle, upc=upc, data_root=None,
                                             multi_stretch=False), env_file=env_file)
    if st.backup_upc_root.startswith("s3://"):
        objs = s3.objects(st.backup_upc_root)
        kinds = {v: 0 for v in BACKUP_KINDS.values()}
        lanes = set()
        for name, _ in objs:
            low = name.lower()
            if "/lane=" not in "/" + low:
                continue
            lane = re.search(r"Lane=([^/]+)", name, re.I)
            if lane:
                lanes.add(lane.group(1))
            for suf, kind in BACKUP_KINDS.items():
                if low.endswith(suf):
                    kinds[kind] += 1
        if not objs:
            notes.append(f"Bronze backup: nothing found under {st.backup_upc_root} - no NSV_Backup data for this survey, "
                         f"so no defect, chainage or geometry tables can be built.")
        else:
            notes.append(f"Bronze backup: {len(lanes)} lane folder(s) {sorted(lanes)}; files: "
                         + ", ".join(f"{k} {n}" for k, n in kinds.items()) + f"; branch used: {st.backup_base_dir}")
            if not any(kinds[k] for k in ("Roughness", "Rutting", "Cracking", "Raveling")):
                notes.append("Bronze backup has no Roughness / Rutting / Cracking / Raveling lane files - "
                             "the defect, chainage and geometry tables cannot be built.")
    try:
        d1_files = [f for f in sorted(list_dir(st.d1_dir)) if f.endswith(".parquet")]
    except Exception:
        d1_files = []
    if not d1_files:
        notes.append(f"Bronze D1: no parquet files in {st.d1_dir}")
    else:
        parts = []
        for f in d1_files[:8]:
            try:
                df = read_parquet_df(f"{st.d1_dir}/{f}")
                parts.append(f"Chainage/geometry file '{f}' has {len(df)} rows and columns {list(df.columns)[:8]}")
            except Exception as e:
                parts.append(f"file '{f}' could not be read ({type(e).__name__})")
        notes.append("Bronze S3 inspection: " + " | ".join(parts))
    return notes


def report_one(s3, silver_root, env_file, s, job, bronze):
    base = f"{silver_root}/Zone={s['zone']}/Phase={s['phase']}/Cycle={s['cycle']}/UPC={s['upc']}"
    summary_text = s3.text(f"{base}/dlm_logs/run_summary.csv")
    runs = list(csv.DictReader(io.StringIO(summary_text))) if summary_text else []
    last = runs[-1] if runs else None
    logs = {n: t for n, t in s3.objects(f"{base}/dlm_logs") if n.endswith(".log")}
    log_name = (last or {}).get("log_file") or (sorted(logs)[-1] if logs else "")
    log_time = logs.get(log_name)
    log_text = s3.text(f"{base}/dlm_logs/{log_name}") if log_name else None
    dq_text = s3.text(f"{base}/dlm_logs/dq_report.csv")
    dq_rows = list(csv.DictReader(io.StringIO(dq_text))) if dq_text else []
    parquets = {n: t for n, t in s3.objects(f"{base}/dlm_kpi_new") if n.endswith(".parquet") and "/" not in n}

    # parquets written by the latest run vs files left from an earlier run
    fresh, old = sorted(parquets), []
    if log_time is not None and last and str(last.get("seconds", "")).isdigit():
        start = log_time - timedelta(seconds=int(last["seconds"]) + 120)
        fresh = sorted(n for n, t in parquets.items() if t >= start)
        old = sorted(n for n, t in parquets.items() if t < start)
    have = {n[:-len(".parquet")] for n in fresh}
    missing = [t for t in EXPECTED_TABLES if t not in have]

    # job status
    job_status, job_error = job if job else ("", "")
    run_status = (last or {}).get("status", "")
    status = job_status or ({"SUCCESS": "SUCCESS", "FAILED": "FAIL"}.get(run_status, run_status) if last else "NO RUN LOG")
    err = (job_error or (last or {}).get("error", "") or "").strip()

    # DQ
    n = {k: int(float((last or {}).get(f"dq_{k}") or 0)) for k in ("pass", "warn", "fail", "skip")}
    if not last and dq_rows:                                    # summary missing: count from the report
        for r in dq_rows:
            k = str(r.get("status", "")).lower()
            if k in n:
                n[k] += 1
    fails = [r for r in dq_rows if str(r.get("status", "")).upper() == "FAIL"]
    warns = [r for r in dq_rows if str(r.get("status", "")).upper() == "WARN"]
    dq_status = "NO DQ REPORT" if not dq_rows else ("FAIL" if fails else ("WARN" if warns else "PASS"))

    chainage_empty = any(r.get("check") == "master_chainage empty" for r in fails)
    issues = []
    if status in ("FAIL", "FAILED", "INTERRUPTED", "NOT RUN"):
        issues.append(f"Job {status}" + (f": {err}" if err else "") + (f" (log: dlm_logs/{log_name})" if log_name else ""))
    if not last:
        issues.append("No run_summary.csv in Silver: the survey has no run with run logs (never run, or the Silver path "
                      "is different).")
    if missing and last:
        issues.append(f"Only {len(have)} of 18 Parquet tables were created in the latest run. Not built: {', '.join(missing)}.")
    elif missing:
        issues.append(f"No parquet tables of a run with run logs in Silver ({len(parquets)} file(s) in dlm_kpi_new).")
    if bronze and (missing or not last):                    # why: what Bronze holds for this survey
        try:
            issues += bronze_inspection(s3, env_file, s["zone"], s["phase"], s["cycle"], s["upc"])
        except Exception as e:
            issues.append(f"Bronze inspection failed: {type(e).__name__}: {e}")
    if old:
        issues.append(f"{len(old)} parquet file(s) in dlm_kpi_new are older than the latest run (left from an earlier "
                      f"run, not rebuilt now): {', '.join(old)}.")
    issues += [explain_check(r) for r in fails]
    issues += ["Warning: " + explain_check(r) for r in warns]
    if issues:                                              # run-log warnings only explain a survey that has a problem
        issues += log_warnings(log_text)

    if not missing:
        p18 = "YES - all 18 parquets exist."
    elif not last:
        p18 = f"NO - no run with run logs in Silver ({len(parquets)} parquet file(s) in dlm_kpi_new)."
    else:
        p18 = f"NO - Only {len(have)} of 18 parquets exist. Not built: {', '.join(missing)}."
        if chainage_empty:
            p18 += " The chainage and geometry tables have 0 rows, so the rest of the 18 tables could not be built."
    if old:
        p18 += f" ({len(old)} older file(s) from an earlier run also in the folder.)"

    if status in ("FAIL", "FAILED", "INTERRUPTED", "NOT RUN"):
        error_txt = err or f"Job {status}."
    elif not last:
        error_txt = "No run log in Silver."
    elif fails:
        error_txt = "No job error. The job finished, but data checks found problems."
    elif warns:
        error_txt = "No job error. The job finished, data checks have warnings only."
    else:
        error_txt = "No job error. All data checks passed."

    explanation = ("{ " + ", ".join(f"Issue {i} : {t}" for i, t in enumerate(issues, 1)) + " }") if issues else ""
    return [s["zone"], s["phase"], s["cycle"], s["upc"], status, len(have), p18, n["fail"], error_txt, dq_status,
            len(fails), explanation,
            n["pass"], n["warn"], n["skip"], sum(n.values()), (last or {}).get("finished", ""), s["batch"], base]


def main():
    ap = argparse.ArgumentParser(description="CSV of DQ results per survey for batch files (read-only).")
    ap.add_argument("batch_files", nargs="+", help="batch .txt files (UPC ZONE PHASE CYCLE per line)")
    ap.add_argument("--env-file", default=str(ROOT / ".env"))
    ap.add_argument("--out", default="")
    ap.add_argument("--no-bronze", action="store_true", help="skip the Bronze listing for incomplete surveys")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    env = parse_env_file(args.env_file) if os.path.exists(args.env_file) else {}
    silver = (os.environ.get("SILVER_S3_ROOT") or env.get("SILVER_S3_ROOT") or "").rstrip("/")
    region = os.environ.get("AWS_REGION") or env.get("AWS_REGION") or "ap-south-1"
    if not silver.startswith("s3://"):
        sys.exit(f"SILVER_S3_ROOT not found in {args.env_file} (got {silver!r}) - run from the repo root with the .env there.")

    surveys = read_batches(args.batch_files)
    jobs = batch_job_status(args.batch_files)
    s3 = S3(region)
    print(f"{len(surveys)} surveys from {len(args.batch_files)} batch file(s); Silver: {silver}", flush=True)

    def one(s):
        key = (s["upc"], s["phase"], s["cycle"])
        try:
            return report_one(s3, silver, args.env_file, s, jobs.get(key), not args.no_bronze)
        except Exception as e:
            return [s["zone"], s["phase"], s["cycle"], s["upc"], "CHECK ERROR", "", "", "", f"{type(e).__name__}: {e}",
                    "", "", "", "", "", "", "", "", s["batch"], ""]

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        rows = list(ex.map(one, surveys))
    for s, r in zip(surveys, rows):
        print(f"  {s['batch']:16s} {s['upc']:20s} P{s['phase']} C{s['cycle']}  job={r[4]:<11} parquets={r[5]!s:>2}  "
              f"DQ={r[9]:<12} pass={r[12]} warn={r[13]} fail={r[7]}", flush=True)

    out = Path(args.out) if args.out else ROOT / "logs" / f"batch_dq_report_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        w.writerows(rows)

    total = len(rows)
    count = lambda i, v: sum(1 for r in rows if r[i] == v)
    print(f"\nTOTAL {total} surveys | job SUCCESS {count(4, 'SUCCESS')} | DQ PASS {count(9, 'PASS')}, WARN {count(9, 'WARN')}, "
          f"FAIL {count(9, 'FAIL')} | all 18 parquets {sum(1 for r in rows if str(r[6]).startswith('YES'))}")
    for b in sorted({s['batch'] for s in surveys}):
        rb = [r for s, r in zip(surveys, rows) if s["batch"] == b]
        print(f"  {b}: {len(rb)} surveys | DQ PASS {sum(r[9] == 'PASS' for r in rb)}, WARN {sum(r[9] == 'WARN' for r in rb)}, "
              f"FAIL {sum(r[9] == 'FAIL' for r in rb)}")
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
