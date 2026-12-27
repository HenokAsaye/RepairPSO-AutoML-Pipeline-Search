#!/bin/bash
# Runs all journal studies one after another (resumable). Sleep is blocked by systemd-inhibit (see run_log.txt).
cd "$(dirname "$0")/.."
PY=/home/henok/selected_new_assignment/submission/code/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
for s in main cons w300 w900; do
  $PY run_journal.py --study $s --jobs 6 2>&1 | grep --line-buffered -v -iE 'warn|pkg_resources|import pkg'
done
echo "ALL STUDIES FINISHED $(date)"
