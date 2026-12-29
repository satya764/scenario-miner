"""The labelling server saves every answer, rejects bad ones, and serves only clips."""

import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("label_tool", Path(__file__).parent.parent / "tools" / "label.py")


@pytest.fixture
def server(tmp_path, monkeypatch):
    mod = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(mod)
    (tmp_path / "labeling" / "clips").mkdir(parents=True)
    (tmp_path / "labeling" / "items.json").write_text(json.dumps(
        [{"query_id": "q1", "question": "A thing happens", "scenario_id": "s1"}]))
    (tmp_path / "labeling" / "clips" / "s1.gif").write_bytes(b"GIF89a")
    (tmp_path / "secret.txt").write_text("nope")
    monkeypatch.setattr(mod, "LABELING", tmp_path / "labeling")
    monkeypatch.setattr(mod, "LABELS", tmp_path / "evals" / "labels.jsonl")
    srv = mod.ThreadingHTTPServer(("127.0.0.1", 0), mod.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(url + "/api/label", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def test_answer_is_saved_and_latest_wins(server):
    url, tmp = server
    post(url, {"query_id": "q1", "scenario_id": "s1", "answer": "yes"})
    post(url, {"query_id": "q1", "scenario_id": "s1", "answer": "no"})
    state = json.loads(urllib.request.urlopen(url + "/api/state").read())
    assert state["labels"] == {"q1|s1": "no"}
    assert len((tmp / "evals" / "labels.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("body", [{"query_id": "q1", "scenario_id": "s1", "answer": "maybe"},
                                  {"query_id": "q1", "answer": "yes"}, "not json"])
def test_bad_answers_are_refused(server, body):
    url, tmp = server
    with pytest.raises(urllib.error.HTTPError) as err:
        if isinstance(body, str):
            urllib.request.urlopen(urllib.request.Request(url + "/api/label", data=body.encode()))
        else:
            post(url, body)
    assert err.value.code == 400
    assert not (tmp / "evals" / "labels.jsonl").exists()


def test_serves_clips_but_nothing_else(server):
    url, _ = server
    assert urllib.request.urlopen(url + "/clips/s1.gif").read() == b"GIF89a"
    for path in ["/clips/../../secret.txt", "/clips/%2e%2e/%2e%2e/secret.txt", "/secret.txt", "/clips/s1.txt"]:
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(url + path)
        assert err.value.code == 404


def test_agreement_counts_and_kappa(tmp_path, monkeypatch, capsys):
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("agreement", Path(__file__).resolve().parent.parent / "scripts" / "agreement.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    claude = tmp_path / "c.jsonl"
    audit = tmp_path / "a.jsonl"
    rows = [("q", "s1", "yes"), ("q", "s2", "no"), ("q", "s3", "yes"), ("q", "s4", "no")]
    claude.write_text("".join(json.dumps({"query_id": q, "scenario_id": s, "answer": a}) + "\n" for q, s, a in rows))
    person = [("q", "s1", "yes"), ("q", "s2", "no"), ("q", "s3", "no"), ("q", "s4", "unsure"), ("q", "s9", "yes")]
    audit.write_text("".join(json.dumps({"query_id": q, "scenario_id": s, "answer": a}) + "\n" for q, s, a in person))
    monkeypatch.setattr(mod, "CLAUDE", [str(claude)])
    mod.main(str(audit))
    out = capsys.readouterr().out
    assert "agreement 2/3 = 67%" in out and "(+1 unsure)" in out and "s3" in out
    assert abs(mod.kappa([("yes", "yes"), ("no", "no")]) - 1.0) < 1e-9


def test_other_websites_cannot_post_or_read(server):
    url, tmp = server
    body = json.dumps({"query_id": "q1", "scenario_id": "s1", "answer": "yes"}).encode()
    evil = urllib.request.Request(url + "/api/label", data=body,
                                  headers={"Content-Type": "application/json", "Origin": "https://evil.example"})
    form = urllib.request.Request(url + "/api/label", data=body, headers={"Content-Type": "text/plain"})
    rebind = urllib.request.Request(url + "/api/state", headers={"Host": "evil.example:80"})
    for req, code in [(evil, 403), (form, 400), (rebind, 403)]:
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == code
    assert not (tmp / "evals" / "labels.jsonl").exists()
    same = urllib.request.Request(url + "/api/label", data=body,
                                  headers={"Content-Type": "application/json", "Origin": url})
    assert urllib.request.urlopen(same).status == 200


def test_state_names_the_answer_file(server):
    url, _ = server
    assert json.loads(urllib.request.urlopen(url + "/api/state").read())["file"].endswith("labels.jsonl")


def test_time_on_clip_is_saved(server):
    url, tmp = server
    post(url, {"query_id": "q1", "scenario_id": "s1", "answer": "yes", "seconds_on_clip": 12.34})
    row = json.loads((tmp / "evals" / "labels.jsonl").read_text())
    assert row["seconds_on_clip"] == 12.3
