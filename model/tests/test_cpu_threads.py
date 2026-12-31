import pytest
import torch

from stratagem_model import cpu_threads
from stratagem_model.config import ModelConfig
from stratagem_model.model import StratagemLM


def _model():
    torch.manual_seed(0)
    return StratagemLM(ModelConfig(vocab_size=259, context_length=96, d_model=32, n_heads=2, n_layers=1)).eval()


@pytest.fixture(autouse=True)
def _keep_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


def test_parse_threads():
    assert cpu_threads.parse_threads("auto") is None
    assert cpu_threads.parse_threads(" AUTO ") is None
    assert cpu_threads.parse_threads("") is None
    assert cpu_threads.parse_threads(None) is None
    assert cpu_threads.parse_threads("8") == 8
    assert cpu_threads.parse_threads(3) == 3
    for bad in ("0", "-2", "many", "2.5"):
        with pytest.raises(ValueError):
            cpu_threads.parse_threads(bad)


def test_candidates_cover_small_and_big_servers():
    assert cpu_threads.candidates(1) == [1]
    assert cpu_threads.candidates(4) == [1, 2, 4]
    # An R740 with two 20-core Xeons has 80 logical CPUs: never more than MAX_TRY tried.
    big = cpu_threads.candidates(80)
    assert big[0] == 1 and max(big) == cpu_threads.MAX_TRY
    assert 40 not in big  # half of 80 is above the cap
    assert 24 in cpu_threads.candidates(48)  # half of 48 (one per real core) is tried
    assert cpu_threads.candidates(12) == [1, 2, 4, 6, 8, 12]


def test_pick_fastest_prefers_fewer_threads_when_close():
    assert cpu_threads.pick_fastest({1: 4.0, 2: 2.0, 4: 1.0, 8: 1.2}) == 4
    # 8 threads is 2% faster than 4: not worth tying up four more threads.
    assert cpu_threads.pick_fastest({4: 1.0, 8: 0.98}) == 4
    with pytest.raises(ValueError):
        cpu_threads.pick_fastest({})


def test_cgroup_limit_v2_and_v1(tmp_path):
    (tmp_path / "cpu.max").write_text("400000 100000\n")
    assert cpu_threads.cgroup_cpu_limit(tmp_path) == 4.0
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cpu_threads.cgroup_cpu_limit(tmp_path) is None
    old = tmp_path / "v1"
    (old / "cpu").mkdir(parents=True)
    (old / "cpu" / "cpu.cfs_quota_us").write_text("150000\n")
    (old / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert cpu_threads.cgroup_cpu_limit(old) == 1.5
    (old / "cpu" / "cpu.cfs_quota_us").write_text("-1\n")
    assert cpu_threads.cgroup_cpu_limit(old) is None
    assert cpu_threads.cgroup_cpu_limit(tmp_path / "missing") is None


def test_usable_cpus_respects_a_limit():
    assert cpu_threads.usable_cpus(limit=1.5) <= 2
    assert cpu_threads.usable_cpus(limit=0.2) == 1
    assert cpu_threads.usable_cpus() >= 1


def test_auto_keeps_the_fastest_count():
    fake = {1: 0.8, 2: 0.4, 4: 0.2, 8: 0.21, 16: 0.5}

    def timer(model, steps, repeats):
        return fake[torch.get_num_threads()]

    info = cpu_threads.choose_threads(_model(), "auto", cpus=16, timer=timer)
    assert info["threads"] == 4 and torch.get_num_threads() == 4
    assert "4 of 16" in info["note"] and info["words_per_second"][4] == 80.0


def test_a_number_is_used_but_capped():
    info = cpu_threads.choose_threads(_model(), "2", cpus=8)
    assert info["threads"] == 2 and torch.get_num_threads() == 2
    info = cpu_threads.choose_threads(_model(), 64, cpus=1)
    assert info["threads"] == 1 and "asked for 64" in info["note"]


def test_a_broken_timer_never_stops_the_server():
    def timer(model, steps, repeats):
        raise RuntimeError("no timing here")

    before = torch.get_num_threads()
    info = cpu_threads.choose_threads(_model(), "auto", cpus=4, timer=timer)
    assert info["threads"] == before and "couldn't run" in info["note"]


def test_real_timing_runs_on_a_tiny_model():
    info = cpu_threads.choose_threads(_model(), "auto", cpus=2)
    assert info["threads"] in (1, 2)


def test_speed_table_and_summary_say_where_numbers_come_from():
    report = cpu_threads.speed_table(_model(), cpus=2, words=4)
    assert [row["threads"] for row in report["rows"]] == [1, 2]
    assert set(report["best_threads"]) <= {"float32", "int8"}
    text = cpu_threads.summary_markdown(report, "a test machine")
    assert "not R740 numbers" in text and "a test machine" in text and "| 2 |" in text


def test_server_rejects_bad_threads(monkeypatch, capsys):
    from stratagem_model import serve

    monkeypatch.setattr("sys.argv", ["stratagem-serve", "--checkpoint", "x", "--threads", "lots"])
    with pytest.raises(SystemExit):
        serve.main()
    assert "--threads" in capsys.readouterr().err
