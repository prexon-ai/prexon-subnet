import json
import os
import time

from evaluation import telemetry


def test_cpu_shares_and_process_ticks_read_proc(tmp_path):
    (tmp_path / "stat").write_text("cpu  100 0 50 800 20 0 0 30\ncpu0 1 2 3\n")
    before = telemetry.cpu_times(tmp_path)
    after = {**before, "user": 200, "idle": 880, "steal": 50}
    # 100 user + 80 idle + 20 steal ticks passed.
    assert telemetry.cpu_shares(before, after) == {
        "user": 50.0,
        "nice": 0.0,
        "system": 0.0,
        "idle": 40.0,
        "iowait": 0.0,
        "irq": 0.0,
        "softirq": 0.0,
        "steal": 10.0,
    }
    assert telemetry.cpu_shares(before, before) == {}
    for pid, name, user, system in ((7, "sglang::schedul", 120, 30), (8, "python (x)", 5, 5)):
        (tmp_path / str(pid)).mkdir()
        fields = ["S"] + ["0"] * 10 + [str(user), str(system)] + ["0"] * 5
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) {' '.join(fields)}\n")
    (tmp_path / "9").mkdir()  # A process that exited between listing and reading.
    assert telemetry.process_ticks(tmp_path) == {"sglang::schedul": 150, "python (x)": 10}


def test_vcpu_speeds_restore_affinity():
    usable = os.sched_getaffinity(0)
    speeds = telemetry.vcpu_speeds(repeats=1)
    assert set(speeds) == usable and all(seconds > 0 for seconds in speeds.values())
    assert os.sched_getaffinity(0) == usable


def test_recording_writes_host_facts_and_stops(tmp_path):
    with telemetry.recording(tmp_path / "logs"):
        deadline = time.time() + 30
        out = tmp_path / "logs/telemetry.jsonl"
        while time.time() < deadline and not (out.exists() and out.read_text().strip()):
            time.sleep(0.2)
    first = json.loads(out.read_text().splitlines()[0])
    assert first["host"]["cpu_count"] == os.cpu_count()
    assert isinstance(first["host"]["gpu_settings"], (list, str))
