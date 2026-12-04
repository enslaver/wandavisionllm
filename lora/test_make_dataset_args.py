"""Trace arguments and the sampling cap (a big trace folder overflows the shell argument list)."""
import json
import os

import make_dataset as md


def test_directory_expands_to_its_traces_newest_first(tmp_path):
    for n, name in enumerate(["old.json", "new.json", "mid.json"]):
        (tmp_path / name).write_text("{}")
        t = {"old.json": 100, "new.json": 300, "mid.json": 200}[name]
        os.utime(tmp_path / name, (t, t))
    (tmp_path / "notes.txt").write_text("x")
    extra = tmp_path / "notes.txt"
    got = md.trace_files([str(tmp_path), str(extra), str(tmp_path / "missing_dir")])
    assert [os.path.basename(p) for p in got] == ["new.json", "mid.json", "old.json", "notes.txt"]  # a missing path is skipped


def test_max_points_caps_tool_call_sampling(tmp_path, monkeypatch):
    def trace(path):
        call = {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": path})}}
        return {"tier": "opus", "tools": [{"type": "function", "function": {"name": "Bash", "parameters": {}}}],
                "messages": [{"role": "user", "content": "go " + path},
                             {"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": "c1", "content": "Exit code 1\nboom"}]}
    traces = tmp_path / "traces"
    traces.mkdir()
    for i in range(3):
        (traces / f"t{i}.json").write_text(json.dumps(trace(f"cmd{i}")))
    asked = []

    def fake_chat(messages, tools, max_tokens, temperature):
        asked.append(tools is not None)
        if tools is None:
            return "", "YES", []
        return "", "", [{"id": "x", "name": "Bash", "arguments": '{"command": "ls"}'}]

    monkeypatch.setattr(md, "chat", fake_chat)
    monkeypatch.setattr(md, "seq_limit", lambda: (None, 0))
    monkeypatch.setattr("sys.argv", ["make_dataset.py", str(traces), "--out", str(tmp_path / "out"),
                                     "--tier", "opus", "--k", "2", "--max-points", "1"])
    md.main()
    assert asked.count(True) == 2  # k samples for one point only
    assert len((tmp_path / "out" / "cache.jsonl").read_text().splitlines()) == 1
