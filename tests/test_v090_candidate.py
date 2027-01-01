from pathlib import Path
import sys
import shutil
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from audit_annual_panel import audit
from release_integrity import verify,RC_MANIFEST,PUBLICATION_MANIFEST

def test_annual_panel_aggregates():
    assert audit()['seed_policy_paths']==12

def test_candidate_and_historical_integrity():
    assert verify(ROOT,PUBLICATION_MANIFEST)==668
    assert verify(ROOT,RC_MANIFEST)==833

def test_inconsistent_ledger_rejected(tmp_path):
    p=tmp_path/'research/qualification_v090'
    shutil.copytree(ROOT/'research/qualification_v090',p)
    a=pd.read_csv(p/'annual_energy_ledger.csv')
    a.loc[1,'ENS_MWh']+=1
    a.to_csv(p/'annual_energy_ledger.csv',index=False)
    with pytest.raises(AssertionError): audit(tmp_path)


def test_publication_manifest_with_windows_separator():
    # The public evidence CLI passes str(relative_path), Windows uses backslashes.
    assert verify(ROOT,PUBLICATION_MANIFEST.replace("/",chr(92)))==668


def test_missing_release_manifest_fails(tmp_path,monkeypatch):
    import release_integrity as ri
    monkeypatch.setattr(ri,"RC_MANIFEST",str(tmp_path/"absent.sha256"))
    monkeypatch.setattr(sys,"argv",["release_integrity.py"])
    with pytest.raises(FileNotFoundError):
        ri.main()


def test_version_agreement():
    from importlib.metadata import version
    assert version("gridtherm")=="1.0.0rc1"
    assert "version: 1.0.0rc1" in (ROOT/"CITATION.cff").read_text(encoding="utf-8").splitlines()
    assert (ROOT/"README.md").read_text(encoding="utf-8").splitlines()[0]=="# GridTherm v1.0.0rc1"
