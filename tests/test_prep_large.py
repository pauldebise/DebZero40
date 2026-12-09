"""Tests du plan de préparation des shards (scripts/prep_large.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from prep_large import read_plan  # noqa: E402


def test_read_plan_accepte_les_trois_splits(tmp_path):
    plan = tmp_path / "tars.txt"
    plan.write_text(
        "# commentaire\ntrain a.tar\n\nsel b.tar\nval c.tar\n",
        encoding="utf-8",
    )
    assert read_plan(plan) == [("train", "a.tar"), ("sel", "b.tar"), ("val", "c.tar")]


def test_read_plan_refuse_un_split_inconnu(tmp_path):
    plan = tmp_path / "tars.txt"
    plan.write_text("test a.tar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ligne invalide"):
        read_plan(plan)


def test_read_plan_refuse_une_ligne_sans_nom(tmp_path):
    plan = tmp_path / "tars.txt"
    plan.write_text("train\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ligne invalide"):
        read_plan(plan)


def test_read_plan_refuse_un_fichier_vide(tmp_path):
    plan = tmp_path / "tars.txt"
    plan.write_text("# rien\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="est vide"):
        read_plan(plan)
