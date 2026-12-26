from pathlib import Path
import runpy


def test_confirmation_design():
    script = Path(__file__).resolve().parents[1] / "tools/size_confirmation.py"
    rows = list(runpy.run_path(str(script))["plan"]())
    assert len(rows) == 12
    assert [max(n for _, _, _, f, n in rows if f == factor)
            for factor in (1, 1.25, 1.5)] == [21, 30, 42]
