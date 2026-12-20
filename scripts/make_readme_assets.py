"""Draw the README's animated graphics (SVG) from the pipeline's real table names.

    python scripts/make_readme_assets.py

- docs/assets/pipeline.svg   sources -> landing -> bronze -> silver -> gold, data flowing
- docs/assets/server.svg     the Docker Compose stack on the 8 GB MacBook Air, memory caps

The motion is CSS inside each SVG, so it plays in a GitHub README (where scripts can't
run); viewers who ask for reduced motion get the finished picture. Standard library only.
tests/test_readme_assets.py fails if a file goes stale.
"""

from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
MONO = "ui-monospace, 'SF Mono', Menlo, Consolas, monospace"
BG, PANEL, LINE, TEXT, MUTED = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
LAYER = {"source": "#58a6ff", "landing": "#8b949e", "bronze": "#cd7f32", "silver": "#c0c7d0",
         "gold": "#e3b341", "use": "#bc8cff"}
REDUCE = ("@media (prefers-reduced-motion: reduce) { * { animation: none !important; "
          "opacity: 1 !important; } .flow { stroke-dasharray: none !important; } "
          ".bar { transform: scaleX(1) !important; } }")

SOURCES = [("Tiingo", "daily prices, adjusted"), ("Alpha Vantage", "backup prices"),
           ("FRED", "rates, CPI, jobs, yields"), ("SEC EDGAR", "10-K financials"),
           ("RSS feeds", "Fed, SEC, BLS, BEA")]
SILVER = ["prices_daily", "macro_observations", "fundamentals", "news_headlines"]
GOLD = ["gold_price_features", "gold_ticker_snapshot", "gold_macro_monthly",
        "gold_fundamentals_annual", "gold_news_recent", "gold_signals_daily",
        "gold_ml_features"]
# Which silver table each gold model reads.
GOLD_FROM = [0, 0, 1, 2, 3, 0, 0]
NODE_W, NODE_H = 190, 46


def _svg(w: int, h: int, label: str, style: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-label="{escape(label)}">',
        f"<style>{style}\n{REDUCE}</style>",
        *body,
        "</svg>",
    ]) + "\n"


def _node(x: float, y: float, title: str, sub: str, layer: str, delay: float,
          w: int = NODE_W, mono: bool = False) -> str:
    font = MONO if mono else SANS
    return "\n".join([
        f'<g class="node" style="animation-delay:{delay:.2f}s">',
        f'<rect x="{x}" y="{y}" width="{w}" height="{NODE_H}" rx="9" fill="{PANEL}" '
        f'stroke="{LINE}"/>',
        f'<rect x="{x}" y="{y}" width="4" height="{NODE_H}" rx="2" fill="{LAYER[layer]}"/>',
        f'<text x="{x + 14}" y="{y + 20}" fill="{TEXT}" font-family="{font}" '
        f'font-size="{12 if mono else 13}" font-weight="600">{escape(title)}</text>',
        f'<text x="{x + 14}" y="{y + 36}" fill="{MUTED}" font-family="{SANS}" '
        f'font-size="11">{escape(sub)}</text>',
        "</g>",
    ])


def _flow(x1: float, y1: float, x2: float, y2: float, color: str, delay: float) -> str:
    mx = (x1 + x2) / 2
    return (f'<path class="flow" d="M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}" fill="none" '
            f'stroke="{color}" stroke-width="1.6" stroke-opacity="0.75" '
            f'style="animation-delay:{delay:.2f}s"/>')


def _header(x: float, label: str, layer: str) -> str:
    return (f'<text x="{x}" y="34" fill="{LAYER[layer]}" font-family="{SANS}" font-size="12" '
            f'font-weight="700" letter-spacing="1.5">{escape(label.upper())}</text>')


def pipeline_svg() -> str:
    w, h = 1180, 400
    cols = {"source": 20, "landing": 250, "bronze": 470, "silver": 680, "gold": 900}
    body = [f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>']
    for label, layer in [("Free sources", "source"), ("Landing", "landing"),
                         ("Bronze", "bronze"), ("Silver", "silver"), ("Gold", "gold")]:
        body.append(_header(cols[layer] + 4, label, layer))

    def ys(n: int, top: int = 52, bottom: int = 372) -> list[float]:
        step = (bottom - top - NODE_H) / max(n - 1, 1)
        return [top + i * step for i in range(n)]

    src_y, silver_y, gold_y = ys(len(SOURCES)), ys(len(SILVER), 70, 352), ys(len(GOLD))
    land_y, bronze_y = (h - NODE_H) / 2 - 10, (h - NODE_H) / 2 - 10
    mid = NODE_H / 2
    for i, y in enumerate(src_y):
        body.append(_flow(cols["source"] + NODE_W, y + mid, cols["landing"], land_y + mid,
                          LAYER["source"], i * 0.15))
    body.append(_flow(cols["landing"] + 180, land_y + mid, cols["bronze"], bronze_y + mid,
                      LAYER["bronze"], 0.8))
    for i, y in enumerate(silver_y):
        body.append(_flow(cols["bronze"] + 180, bronze_y + mid, cols["silver"], y + mid,
                          LAYER["silver"], 1.1 + i * 0.1))
    for i, y in enumerate(gold_y):
        body.append(_flow(cols["silver"] + NODE_W, silver_y[GOLD_FROM[i]] + mid,
                          cols["gold"], y + mid, LAYER["gold"], 1.6 + i * 0.1))
    for i, ((name, sub), y) in enumerate(zip(SOURCES, src_y, strict=True)):
        body.append(_node(cols["source"], y, name, sub, "source", i * 0.12))
    body.append(_node(cols["landing"], land_y, "JSON per API call", "atomic writes", "landing",
                      0.6, w=180))
    body.append(_node(cols["bronze"], bronze_y, "raw_events", "Delta, raw payload", "bronze",
                      0.9, w=180, mono=True))
    subs = ["MERGE, Tiingo beats backup", "MERGE, revisions win", "MERGE, latest 10-K wins",
            "MERGE on headline id"]
    for i, (name, y) in enumerate(zip(SILVER, silver_y, strict=True)):
        body.append(_node(cols["silver"], y, name, subs[i], "silver", 1.2 + i * 0.1, mono=True))
    gsubs = ["returns, SMA, vol, drawdown", "trend vs SPY", "CPI YoY, yield curve",
             "growth, margins, ROE", "last 30 days", "Buy / Hold / Trim + reason",
             "point-in-time features + label"]
    for i, (name, y) in enumerate(zip(GOLD, gold_y, strict=True)):
        body.append(_node(cols["gold"], y, name, gsubs[i], "gold", 1.7 + i * 0.1, w=260,
                          mono=True))
    style = (".node { opacity: 0; animation: in .6s ease-out forwards; } "
             "@keyframes in { to { opacity: 1; } } "
             ".flow { stroke-dasharray: 5 7; animation: dash 1.4s linear infinite; } "
             "@keyframes dash { to { stroke-dashoffset: -24; } }")
    return _svg(w, h, "Five free sources land as JSON, append to a bronze Delta table, merge "
                "into four silver tables, and dbt builds seven gold tables in DuckDB", style, body)


# (service, what it does, memory cap in MB) - must match docker-compose.yml
SERVICES = [("postgres", "Dagster run history", 384), ("s3 (SeaweedFS)", "Delta tables", 512),
            ("dagster-webserver", "UI on :3000", 768),
            ("dagster-daemon", "schedule + pipeline runs", 1536)]
TOTAL_MB = 8192


def server_svg() -> str:
    w, h = 1180, 300
    body = [f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>',
            f'<text x="28" y="40" fill="{TEXT}" font-family="{SANS}" font-size="16" '
            f'font-weight="700">MacBook Air 2015 · Ubuntu Server · Docker Compose</text>',
            f'<text x="28" y="62" fill="{MUTED}" font-family="{SANS}" font-size="12">'
            f'Memory caps per container, out of 8 GB. Weekdays 6:30 PM Central the daemon '
            f'runs the pipeline.</text>']
    x0, bar_w = 300, 820
    colors = [LAYER["source"], LAYER["silver"], LAYER["use"], LAYER["gold"]]
    for i, (name, what, mb) in enumerate(SERVICES):
        y = 90 + i * 44
        body += [
            f'<text x="28" y="{y + 15}" fill="{TEXT}" font-family="{MONO}" font-size="13">'
            f"{escape(name)}</text>",
            f'<text x="28" y="{y + 31}" fill="{MUTED}" font-family="{SANS}" font-size="11">'
            f"{escape(what)}</text>",
            f'<rect x="{x0}" y="{y + 6}" width="{bar_w}" height="16" rx="8" fill="{PANEL}" '
            f'stroke="{LINE}"/>',
            f'<rect class="bar" x="{x0}" y="{y + 6}" width="{bar_w * mb / TOTAL_MB:.1f}" '
            f'height="16" rx="8" fill="{colors[i]}" style="animation-delay:{i * 0.25:.2f}s"/>',
            f'<text x="{x0 + bar_w * mb / TOTAL_MB + 10:.1f}" y="{y + 19}" fill="{MUTED}" '
            f'font-family="{MONO}" font-size="11">{mb} MB</text>',
        ]
    used = sum(mb for *_, mb in SERVICES)
    body.append(f'<text x="28" y="{h - 22}" fill="{MUTED}" font-family="{SANS}" font-size="12">'
                f"Total cap {used / 1024:.1f} GB, leaving {(TOTAL_MB - used) / 1024:.1f} GB "
                f"for Ubuntu, SSH and a notebook. DuckDB is capped at 512 MB inside dbt.</text>")
    style = (".bar { transform-box: fill-box; transform-origin: left; transform: scaleX(0); "
             "animation: grow 1.2s ease-out forwards; } "
             "@keyframes grow { to { transform: scaleX(1); } }")
    return _svg(w, h, f"Four containers capped at {used} MB of the laptop's 8 GB", style, body)


def compose_caps() -> dict[str, int]:
    """Memory caps as written in docker-compose.yml, for the staleness test."""
    caps, service = {}, None
    for line in (ROOT / "docker-compose.yml").read_text().splitlines():
        if m := re.match(r"^  ([a-z0-9-]+):\s*$", line):
            service = m.group(1)
        elif (m := re.match(r"^\s+mem_limit:\s*(\d+)([mg])", line)) and service:
            caps[service] = int(m.group(1)) * (1024 if m.group(2) == "g" else 1)
    return caps


ASSETS = {"pipeline.svg": pipeline_svg, "server.svg": server_svg}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in ASSETS.items():
        (OUT / name).write_text(draw())
        print(f"wrote docs/assets/{name}")


if __name__ == "__main__":
    main()
