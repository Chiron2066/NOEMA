"""Runs experiments 4 and 5 of EXPERIMENT_PLAN.md one after the other, until a set time.

    python experiments/run_everything.py                             # stops at 08:30 at the latest
    python experiments/run_everything.py --until "2026-12-24 08:30"

Ctrl-C stops it; the same command continues where it stopped. Keeps the Mac awake (plugged in, lid open) and writes
everything it prints to run_everything.log as well.
"""
import argparse
import datetime as dt
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(os.path.dirname(HERE), "run_everything.log")
LARGE = "Qwen/Qwen2.5-7B-Instruct"
STEPS = (("Trust test, small model", ["run_trust_test.py"]),
         ("Detection and retrieval, larger model", ["run_larger_model.py", "--model", LARGE, "--parts", "detection", "retrieval"]),
         ("Trust test, larger model", ["run_trust_test.py", "--model", LARGE]))


def say(text, log):
    line = f"\n=== {dt.datetime.now():%a %H:%M}  {text}"
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def run(command, until, log):
    """Exit code of the script, or None if the time was up."""
    child = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, command[0]), *command[1:]], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")

    def copy():
        for line in child.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    reader = threading.Thread(target=copy, daemon=True)
    reader.start()
    try:
        while child.poll() is None:
            if until and dt.datetime.now() >= until:
                child.send_signal(signal.SIGINT)
                child.wait(120)
                return None
            time.sleep(2)
    except KeyboardInterrupt:
        child.wait(120)
        say("Stopped. The same command continues from here.", log)
        sys.exit(1)
    reader.join(10)
    return child.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", help="latest time, as 2026-12-24 08:30; default: the next 08:30")
    args = ap.parse_args()
    now = dt.datetime.now()
    until = dt.datetime.fromisoformat(args.until) if args.until else now.replace(hour=8, minute=30, second=0, microsecond=0)
    if not args.until and until <= now:
        until += dt.timedelta(days=1)
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    with open(LOG, "a") as log:
        say(f"Running until {until:%a %d %b %H:%M} at the latest", log)
        for name, command in STEPS:
            say(name, log)
            code = run(command, until, log)
            if code:
                say(f"{name}: failed with code {code}. Trying once more from where it stopped.", log)
                time.sleep(10)
                code = run(command, until, log)
            if code is None:
                say(f"{name}: time is up. Evaluating what is there.", log)
                run(command + ["--analyze"], None, log)
                break
            say(f"{name}: " + (f"failed again with code {code}, going on" if code else "finished"), log)
        say("ALL DONE", log)


if __name__ == "__main__":
    main()
