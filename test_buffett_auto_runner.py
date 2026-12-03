import buffett_auto_runner


def test_once_mode_runs_one_cycle_and_exits(monkeypatch, capsys):
    calls = []

    def run_cycle(*, top):
        calls.append(top)
        return None

    monkeypatch.setattr(buffett_auto_runner, "run_cycle", run_cycle)

    assert buffett_auto_runner.main(["--once", "--top", "7"]) == 0
    assert calls == [7]
    assert "No ledger changes" in capsys.readouterr().out


def test_runner_modes_are_mutually_exclusive():
    try:
        buffett_auto_runner._parser().parse_args(["--once", "--continuous"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("runner should reject selecting both modes")
