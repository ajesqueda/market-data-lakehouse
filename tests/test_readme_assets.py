import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("assets", ROOT / "scripts/make_readme_assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


def test_svgs_are_up_to_date():
    for name, draw in assets.ASSETS.items():
        # Ignore the C2PA provenance manifest the files carry; it is not part of the drawing.
        text = (ROOT / "docs/assets" / name).read_text()
        c2pa = r' xmlns:c2pa="[^"]*"|<metadata><c2pa:manifest>.*?</c2pa:manifest></metadata>'
        drawn = re.sub(c2pa, "", text, flags=re.S)
        assert drawn == draw(), (
            f"{name} is stale: run python scripts/make_readme_assets.py")


def test_server_picture_matches_compose_memory_caps():
    caps = assets.compose_caps()
    drawn = {name.split(" ")[0]: mb for name, _, mb in assets.SERVICES}
    assert drawn == {k: v for k, v in caps.items() if k in drawn}
    assert set(drawn) <= set(caps)


def test_picture_names_real_tables():
    from market_lakehouse import silver

    assert assets.SILVER == [t.name for t in silver.TABLES]
    gold_models = sorted(p.stem for p in (ROOT / "dbt/models/gold").glob("*.sql"))
    assert sorted(assets.GOLD) == gold_models
