"""CSC2 — what the site says about the model.

The two payloads `/csc` reads and the methods page, all built from files the
pipeline already wrote: the forecast of the last cycle (csc2.cycle), the
report the trainer saved beside the model in service (csc2.train), and
`docs/csc2-methods.md`. Nothing here computes a forecast or fetches anything;
a file is re-read when its modification time changes.
"""

from __future__ import annotations

import html
import json
import os
import re
import time
from pathlib import Path

from csc2.nodes import TARGETS, buoy_node
from csc2.schema import CSC2_DATA_DIR, CSC2_MODELS_DIR, PROJECT_ROOT

MODELS_DIR = CSC2_MODELS_DIR / "ne"
LATEST_DIR = CSC2_DATA_DIR / "latest"
METHODS_MD = PROJECT_ROOT / "docs" / "csc2-methods.md"

FAMILY_LABEL = {
    "system": "The swell system, as both models see it",
    "euro": "EURO's view of it",
    "gfs": "GFS's view of it",
    "clock": "Lead time, season and hour",
    "run": "How it builds and fades along the run",
    "prev": "How the forecast moved from the runs before",
    "wind": "Wind at the buoy and along the coast",
    "storm": "The storm behind it",
    "chain": "The chain of buoys upstream",
    "recent": "The buoy's own last day",
    "fused": "CSC2's own height estimate",
}

_files: dict = {}


def _read_json(path: Path):
    try:
        m = os.stat(path).st_mtime_ns
    except OSError:
        return None
    hit = _files.get(str(path))
    if hit and hit[0] == m:
        return hit[1]
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    _files[str(path)] = (m, data)
    return data


def current_meta() -> dict | None:
    cur = _read_json(MODELS_DIR / "current.json")
    if not cur:
        return None
    return _read_json(MODELS_DIR / cur["name"] / "meta.json")


def forecast(buoy: str) -> dict | None:
    if buoy not in TARGETS:
        return None
    return _read_json(LATEST_DIR / f"{buoy}.json")


_archive_cache: dict = {"at": 0.0, "data": None}


def _archive() -> dict:
    """How much is on disk, counted at most every ten minutes."""
    if _archive_cache["data"] is not None and time.time() - _archive_cache["at"] < 600:
        return _archive_cache["data"]
    out = {}
    for src in ("gfs", "ecmwf", "gfs_msl"):
        d = CSC2_DATA_DIR / "fields" / src
        runs = sorted(p.stem for p in d.glob("*/*.npz")) if d.exists() else []
        out[src] = {"runs": len(runs), "first": runs[0] if runs else None, "last": runs[-1] if runs else None}
    d = CSC2_DATA_DIR / "forecasts" / "model=EURO" / f"buoy={TARGETS[0]}"
    cyc = sorted(p.stem[6:] for p in d.rglob("cycle=*.parquet")) if d.exists() else []
    out["euro"] = {"runs": len(cyc), "first": cyc[0] if cyc else None, "last": cyc[-1] if cyc else None}
    _archive_cache.update(at=time.time(), data=out)
    return out


def summary() -> dict:
    meta = current_meta() or {}
    rep = meta.get("report") or {}
    try:
        from csc2.progress import read_all
        jobs = [j for j in read_all() if j.get("state") in ("running", "paused", "stalled", "failed")]
    except Exception:
        jobs = []
    model = {k: meta.get(k) for k in (
        "name", "trained_utc", "paired_from", "trained_through", "holdout_from", "holdout_days",
        "n_hours", "n_candidates", "n_candidates_gfs_only", "n_cycles_paired", "n_cycles_gfs_only",
        "n_features", "tolerance", "families")}
    model["nodes"] = [{"id": n, "label": buoy_node(n)["label"]} for n in meta.get("nodes", [])]
    return {
        "model": model if meta else None,
        "report": {k: rep.get(k) for k in ("cv", "holdout", "holdout_reliability", "reliability",
                                            "typical", "importance", "ablation", "folds")},
        "family_labels": FAMILY_LABEL,
        "verification": _read_json(LATEST_DIR / "verification.json"),
        "state": _read_json(LATEST_DIR / "state.json"),
        "archive": _archive(),
        "jobs": jobs,
    }


# ── the methods page ──────────────────────────────────────────────────────────

def _pct(x, nd=1) -> str:
    return "n/a" if x is None else f"{x * 100:.{nd}f}%"


def _num(x, nd=2) -> str:
    return "n/a" if x is None else f"{x:,.{nd}f}"


def _score_table(s: dict | None) -> str:
    if not s:
        return "*No model report on disk yet.*"
    rows = ["| Lead | Hours | CSC2 | EURO | GFS |", "|---|--:|--:|--:|--:|"]
    for b in s.get("by_lead", []):
        rows.append(f"| {b['label']} | {b['n']:,} | **{_pct(b['csc2']['hit'])}** | {_pct(b['euro']['hit'])} | {_pct(b['gfs']['hit'])} |")
    a = s["all"]
    rows.append(f"| **All leads** | {a['n']:,} | **{_pct(a['csc2']['hit'])}** | {_pct(a['euro']['hit'])} | {_pct(a['gfs']['hit'])} |")
    return "\n".join(rows)


def _error_table(s: dict | None) -> str:
    if not s:
        return "*No model report on disk yet.*"
    a = s["all"]
    rows = ["| Measure | CSC2 | EURO | GFS |", "|---|--:|--:|--:|"]
    for label, key, pct in (("Inside the tolerance on both", "hit", True), ("Period within ±0.75 s", "hit_t", True),
                            ("Height within ±1.5 ft", "hit_h", True), ("Mean absolute period error (s)", "mae_t", False),
                            ("Mean absolute height error (ft)", "mae_h", False), ("Mean absolute direction error (°)", "mae_d", False),
                            ("Mean period error (s)", "bias_t", False), ("Mean height error (ft)", "bias_h", False)):
        f = _pct if pct else _num
        rows.append(f"| {label} | {f(a['csc2'][key])} | {f(a['euro'][key])} | {f(a['gfs'][key])} |")
    return "\n".join(rows)


def _buoy_table(s: dict | None) -> str:
    if not s:
        return "*No model report on disk yet.*"
    rows = ["| Buoy | Hours | CSC2 | EURO | GFS |", "|---|--:|--:|--:|--:|"]
    for b, blk in (s.get("by_buoy") or {}).items():
        rows.append(f"| {buoy_node(b)['label']} | {blk['n']:,} | **{_pct(blk['csc2']['hit'])}** | {_pct(blk['euro']['hit'])} | {_pct(blk['gfs']['hit'])} |")
    if s.get("big"):
        g = s["big"]
        rows.append(f"| Either, buoy reading ≥ 3 ft | {g['n']:,} | **{_pct(g['csc2']['hit'])}** | {_pct(g['euro']['hit'])} | {_pct(g['gfs']['hit'])} |")
    return "\n".join(rows)


def _ablation_table(rep: dict) -> str:
    ab = rep.get("ablation")
    if not ab:
        return "*The leave-one-family-out runs have not been made for this model.*"
    full = ab.get("full") or {}
    rows = ["| Inputs | Held-out hit rate | Change | Period error (s) | Height error (ft) |", "|---|--:|--:|--:|--:|",
            f"| Every family | {_pct(full.get('hit'))} | | {_num(full.get('mae_t'))} | {_num(full.get('mae_h'))} |"]
    rest = sorted((k for k in ab if k != "full"), key=lambda k: ab[k]["hit"])
    for fam in rest:
        r = ab[fam]
        d = (r["hit"] - full["hit"]) * 100 if full.get("hit") is not None else None
        rows.append(f"| Without: {FAMILY_LABEL.get(fam, fam).lower()} | {_pct(r['hit'])} | "
                    f"{'n/a' if d is None else f'{d:+.1f} pts'} | {_num(r.get('mae_t'))} | {_num(r.get('mae_h'))} |")
    return "\n".join(rows)


def _importance_table(rep: dict) -> str:
    imp = rep.get("importance")
    if not imp:
        return "*No model report on disk yet.*"
    fams = sorted(set(imp.get("fusion", {})) | set(imp.get("placement", {})),
                  key=lambda f: -(imp.get("placement", {}).get(f, 0)))
    rows = ["| Input family | Fusion (height, direction) | Placement (period, selection) |", "|---|--:|--:|"]
    for f in fams:
        rows.append(f"| {FAMILY_LABEL.get(f, f)} | {_pct(imp.get('fusion', {}).get(f, 0))} | {_pct(imp.get('placement', {}).get(f, 0))} |")
    return "\n".join(rows)


def _typical_table(rep: dict) -> str:
    t = rep.get("typical")
    if not t:
        return "*No model report on disk yet.*"
    rows = ["| Buoy | The one forecast that verifies most often | How often |", "|---|---|--:|"]
    for b, v in t.items():
        rows.append(f"| {buoy_node(b)['label']} | {v['h']} ft at {v['t']} s, every hour | {_pct(v['hit'])} |")
    return "\n".join(rows)


def _deep_verdict(rep: dict) -> str:
    d = rep.get("deep_experiment")
    if not d:
        return "That comparison has not been run for this model."
    w, wo = d["with"], d["without"]
    verdict = ("They are in the model in service." if d.get("kept")
               else "They are left out of the model in service.")
    return (f"With them the cross-validated blocks scored {_pct(w['cv'])} and the held-out season {_pct(w['holdout'])}; "
            f"without them, {_pct(wo['cv'])} and {_pct(wo['holdout'])}. {verdict}")


def _fig_lead(s: dict | None, typical: dict | None) -> str:
    """Hit rate by lead bucket: three lines and the typical-swell floor."""
    if not s or not s.get("by_lead"):
        return ""
    W, H, L, R, T, B = 640, 280, 46, 14, 14, 40
    bl = s["by_lead"]
    n = len(bl)
    ymax = max(0.6, max(max(b[m]["hit"] for m in ("csc2", "euro", "gfs")) for b in bl) + 0.05)
    x = lambda i: L + (W - L - R) * (i + 0.5) / n
    y = lambda v: T + (H - T - B) * (1 - v / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share of forecasts inside the tolerance by lead time">']
    for g in range(0, int(ymax * 10) + 1):
        v = g / 10
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y(v) + 3.5:.1f}" class="tick" text-anchor="end">{int(v * 100)}%</text>')
    if typical:
        fl = sum(v["hit"] for v in typical.values()) / len(typical)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(fl):.1f}" y2="{y(fl):.1f}" class="floor"/>'
                   f'<text x="{W - R - 4}" y="{y(fl) - 5:.1f}" class="tick" text-anchor="end">typical-swell floor</text>')
    for m in ("euro", "gfs", "csc2"):
        pts = " ".join(f"{x(i):.1f},{y(b[m]['hit']):.1f}" for i, b in enumerate(bl))
        out.append(f'<polyline points="{pts}" class="ln {m}"/>')
        for i, b in enumerate(bl):
            out.append(f'<circle cx="{x(i):.1f}" cy="{y(b[m]["hit"]):.1f}" r="3.2" class="pt {m}"/>')
    for i, b in enumerate(bl):
        out.append(f'<text x="{x(i):.1f}" y="{H - B + 16}" class="tick" text-anchor="middle">{html.escape(b["label"])}</text>')
    out.append(f'<text x="{L}" y="{H - 6}" class="key"><tspan class="k csc2">■</tspan> CSC2  <tspan class="k euro" dx="10">■</tspan> EURO  <tspan class="k gfs" dx="10">■</tspan> GFS</text>')
    out.append("</svg>")
    return "".join(out)


def _fig_reliability(rel: list | None) -> str:
    if not rel:
        return ""
    W, H, L, R, T, B = 360, 300, 46, 14, 14, 40
    m = max(0.7, max(max(r["conf"], r["hit"]) for r in rel) + 0.05)
    x = lambda v: L + (W - L - R) * v / m
    y = lambda v: T + (H - T - B) * (1 - v / m)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Stated confidence against the share that verified">']
    for g in range(0, int(m * 10) + 1, 2):
        v = g / 10
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y(v) + 3.5:.1f}" class="tick" text-anchor="end">{int(v * 100)}%</text>'
                   f'<text x="{x(v):.1f}" y="{H - B + 16}" class="tick" text-anchor="middle">{int(v * 100)}%</text>')
    out.append(f'<line x1="{x(0):.1f}" y1="{y(0):.1f}" x2="{x(m):.1f}" y2="{y(m):.1f}" class="floor"/>')
    pts = " ".join(f"{x(r['conf']):.1f},{y(r['hit']):.1f}" for r in rel)
    out.append(f'<polyline points="{pts}" class="ln csc2"/>')
    for r in rel:
        out.append(f'<circle cx="{x(r["conf"]):.1f}" cy="{y(r["hit"]):.1f}" r="3.5" class="pt csc2"/>')
    out.append(f'<text x="{(L + W - R) / 2:.0f}" y="{H - 6}" class="tick" text-anchor="middle">confidence CSC2 stated</text>')
    out.append("</svg>")
    return "".join(out)


def _tokens(meta: dict | None) -> dict[str, str]:
    meta = meta or {}
    rep = meta.get("report") or {}
    ho, cv = rep.get("holdout"), rep.get("cv")
    tol = meta.get("tolerance") or {"period_s": 0.75, "height_ft": 1.5}

    def hit(s, m):
        return _pct(s["all"][m]["hit"]) if s else "n/a"
    t = {
        "model_name": str(meta.get("name", "not yet trained")),
        "trained_date": str(meta.get("trained_utc", "n/a"))[:10],
        "paired_from": str(meta.get("paired_from", "2025-04-28")),
        "trained_through": str(meta.get("trained_through", "n/a"))[:10],
        "holdout_from": str(meta.get("holdout_from", "n/a")),
        "holdout_days": str(meta.get("holdout_days", 80)),
        "n_hours": f"{meta.get('n_hours', 0):,}",
        "n_candidates": f"{meta.get('n_candidates', 0):,}",
        "n_candidates_gfs_only": f"{meta.get('n_candidates_gfs_only', 0):,}",
        "n_cycles_paired": f"{meta.get('n_cycles_paired', 0):,}",
        "n_cycles_gfs_only": f"{meta.get('n_cycles_gfs_only', 0):,}",
        "n_features": str(meta.get("n_features", "n/a")),
        "n_nodes": str(len(meta.get("nodes", [])) or 15),
        "tol_t": f"{tol['period_s']:g}", "tol_h": f"{tol['height_ft']:g}",
        "holdout_hit_csc2": hit(ho, "csc2"), "holdout_hit_euro": hit(ho, "euro"), "holdout_hit_gfs": hit(ho, "gfs"),
        "cv_hit_csc2": hit(cv, "csc2"), "cv_hit_euro": hit(cv, "euro"), "cv_hit_gfs": hit(cv, "gfs"),
        "holdout_n": f"{ho['n_common']:,}" if ho else "n/a", "cv_n": f"{cv['n_common']:,}" if cv else "n/a",
        "band_t": _pct(ho.get("band_t"), 0) if ho else "n/a", "band_h": _pct(ho.get("band_h"), 0) if ho else "n/a",
        "band_t_width": _num(ho.get("band_t_width"), 1) if ho else "n/a",
        "band_h_width": _num(ho.get("band_h_width"), 1) if ho else "n/a",
        "secondary_hit": _pct((ho.get("secondary") or {}).get("hit")) if ho else "n/a",
        "secondary_euro": _pct((ho.get("secondary") or {}).get("euro")) if ho else "n/a",
        "secondary_gfs": _pct((ho.get("secondary") or {}).get("gfs")) if ho else "n/a",
        "secondary_n": f"{(ho.get('secondary') or {}).get('n', 0):,}" if ho else "n/a",
        "cand_per_hour": _num((rep.get("table") or {}).get("candidates_per_hour"), 1),
        "matched_share": _pct((rep.get("table") or {}).get("matched_share"), 0),
        "matched_is_top_share": _pct((rep.get("table") or {}).get("matched_is_top_share"), 0),
        "both_share": _pct((rep.get("table") or {}).get("seen_by_both_share"), 0),
        "persist_44065": _pct(((rep.get("table") or {}).get("persistence") or {}).get("44065"), 0),
        "persist_44097": _pct(((rep.get("table") or {}).get("persistence") or {}).get("44097"), 0),
        "deep_verdict": _deep_verdict(rep),
        "provisional": ("> **A provisional model is in service.** " + str(meta.get("name")) + " was fitted on the cycles since "
                        + str(meta.get("paired_from")) + " only, with fewer trees and fewer blocks than described below, to "
                        "run the site while the full training finishes. The numbers on this page are its own; the procedure "
                        "described is the full one.\n") if "preview" in str(meta.get("name", "")) else "",
        "table:holdout_by_lead": _score_table(ho), "table:cv_by_lead": _score_table(cv),
        "table:holdout_errors": _error_table(ho), "table:cv_errors": _error_table(cv),
        "table:holdout_by_buoy": _buoy_table(ho), "table:cv_by_buoy": _buoy_table(cv),
        "table:ablation": _ablation_table(rep), "table:importance": _importance_table(rep),
        "table:typical": _typical_table(rep),
        "figure:lead": _fig_lead(ho, rep.get("typical")), "figure:lead_cv": _fig_lead(cv, rep.get("typical")),
        "figure:reliability": _fig_reliability(rep.get("holdout_reliability") or rep.get("reliability")),
    }
    return t


_doc_cache: dict = {}


def methods_html() -> str:
    """docs/csc2-methods.md as HTML. `{{name}}` in the file is filled from the
    report of the model in service, so the page's numbers are that model's."""
    import markdown
    cur = _read_json(MODELS_DIR / "current.json") or {}
    meta_path = MODELS_DIR / cur.get("name", "-") / "meta.json"
    try:
        key = (os.stat(METHODS_MD).st_mtime_ns, os.stat(meta_path).st_mtime_ns if meta_path.exists() else 0)
    except OSError:
        return "<p>The methods document is missing.</p>"
    if _doc_cache.get("key") == key:
        return _doc_cache["html"]
    tok = _tokens(current_meta())
    text = re.sub(r"\{\{([a-z0-9_:]+)\}\}", lambda m: tok.get(m.group(1), "n/a"), METHODS_MD.read_text(encoding="utf-8"))
    out = markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "attr_list", "footnotes", "sane_lists", "md_in_html"])
    _doc_cache.update(key=key, html=out)
    return out
