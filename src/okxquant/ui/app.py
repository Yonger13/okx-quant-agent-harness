"""Read-only FastAPI workbench rendering missions, DSL diffs, evidence, and trading accounts."""

from __future__ import annotations

import html
import json
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from okxquant.harness.runner import HarnessRunner
from okxquant.storage.sqlite_store import SQLiteHarnessStore

_DIFF_FIELDS = (
    "enter",
    "exit",
    "target_bps",
    "cooldown_bars",
    "stop_loss_bps",
    "trailing_stop_bps",
    "execution_policy",
)


def compute_spec_diff(
    parent_spec: dict[str, Any] | None,
    child_spec: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute structured field-level rule diff between parent and child strategy/1 specs."""
    if parent_spec is None:
        return {}
    diff: dict[str, dict[str, Any]] = {}
    for key in _DIFF_FIELDS:
        old_val = parent_spec.get(key)
        new_val = child_spec.get(key)
        if old_val != new_val:
            diff[key] = {"from": old_val, "to": new_val}
    return diff


def _page_shell(title: str, body: str, *, show_accounts_nav: bool = False) -> str:
    safe_title = html.escape(title)
    nav_accounts = " · <a href='/accounts' style='color:#9ee8df'>Trading Accounts (Read-Only)</a>"
    nav_html = (
        "<a href='/' style='color:#9ee8df'>Research Missions</a>"
        + (nav_accounts if show_accounts_nav else "")
    )
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{safe_title}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1160px;margin:24px auto;"
        "padding:0 18px;background:#f4f7f7;color:#17323b;line-height:1.6}"
        "header{background:#14313c;color:#fff;padding:18px 22px;"
        "border-radius:10px;margin-bottom:20px}"
        "a{color:#066a6c;text-decoration:none}a:hover{text-decoration:underline}"
        ".card{background:#fff;border:1px solid #d9e4e4;border-radius:10px;padding:16px 20px;"
        "margin-bottom:16px}"
        ".grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}"
        "@media(max-width:860px){.grid{grid-template-columns:1fr}}"
        "table{width:100%;border-collapse:collapse;font-size:13.5px}"
        "th,td{padding:8px 10px;border-bottom:1px solid #e2ebeb;text-align:left;vertical-align:top}"
        "th{background:#21434a;color:#fff}"
        "pre{background:#152f3a;color:#eef6f5;padding:12px;border-radius:8px;overflow:auto;"
        "font-size:12.5px}"
        ".badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#e3f3f1;"
        "color:#0a5d58;font-size:12px;font-weight:600}"
        ".badge-warn{background:#fdeceb;color:#9b1c1c}"
        ".kpi-row{display:flex;flex-wrap:wrap;gap:12px;margin:10px 0}"
        ".kpi{background:#f0f6f6;border:1px solid #d5e5e5;border-radius:8px;padding:8px 14px;"
        "min-width:140px}"
        ".kpi small{display:block;color:#4f6c73;font-size:11.5px}"
        ".kpi strong{font-size:16px;color:#14313c}"
        "</style></head><body>"
        f"<header><h1>{safe_title}</h1>"
        f"<small>{nav_html} · Localhost Read-Only Workbench · No Trading Keys</small></header>"
        f"{body}</body></html>"
    )


def _next_step_guidance(status: str, mission_id: str, db_path: str) -> str:
    if status == "blocked_by_engine":
        return (
            "QUARANTINED: Internal execution/accounting divergence detected. "
            "Inspect regression pack below, fix engine defect, and re-run affected candidates."
        )
    if status == "paused":
        return f"Paused. Resume with: okxq research resume --mission-id {mission_id} --db {db_path}"
    if status == "nominated":
        return (
            "Candidate nominated with complete dev/val/stress/red-team evidence. "
            "Ready for one-shot independent sealed holdout evaluation."
        )
    if status == "budget_exhausted":
        return "Mission hit budget ceiling. Review partial evidence chain and versions below."
    if status == "insufficient_evidence":
        return "Paused due to incomplete capture/missing evidence. Collect full logs before tuning."
    if status == "no_candidate":
        return "Concluded cleanly with no_candidate (no strategy cleared cost & risk gates)."
    return "Active research mission."


def render_mission_report_html(store: SQLiteHarnessStore, mission_id: str) -> str:
    """Render a standalone auditable HTML research report for CLI export or web UI."""
    spec, status, usage = store.get_mission(mission_id)
    runner = HarnessRunner(store)
    scorecard = runner.build_reliability_scorecard(mission_id)
    versions = store.list_strategy_versions(mission_id)
    experiments = store.list_experiments(mission_id)
    evidence_rows = store.list_evidence(mission_id)
    calls = store.list_tool_calls(mission_id)
    decision = store.get_latest_decision(mission_id)
    binding = store.get_mission_binding(mission_id)
    llm_calls = store.list_llm_calls(mission_id)

    spec_by_vid = {v["version_id"]: json.loads(v["spec_json"]) for v in versions}
    rem_candidates = spec.budget.max_unique_candidates - usage.unique_candidates
    rem_calls = spec.budget.max_model_calls - usage.model_calls - usage.model_calls_reserved
    rem_tools = spec.budget.max_tool_calls - usage.tool_calls
    next_step = _next_step_guidance(status.value, mission_id, store.db_path)

    version_rows_html = []
    diff_cards_html = []
    for v in versions:
        vid = str(v["version_id"])
        pid = v["parent_version_id"]
        child_spec = spec_by_vid[vid]
        parent_spec = spec_by_vid.get(pid) if pid else None
        diff = compute_spec_diff(parent_spec, child_spec)
        version_rows_html.append(
            f"<tr><td><strong>{html.escape(vid)}</strong></td>"
            f"<td>{html.escape(str(pid or 'root'))}</td>"
            f"<td>{html.escape(str(v['hypothesis']))}</td>"
            f"<td><code>{html.escape(str(v['canonical_hash'])[:16])}</code></td>"
            f"<td>{v['warmup_bars']}</td></tr>"
        )
        diff_text = (
            json.dumps(diff, indent=2, ensure_ascii=False)
            if diff
            else "(root proposal — no parent diff)"
        )
        diff_cards_html.append(
            f"<div class='card'><h4>{html.escape(vid)} ← {html.escape(str(pid or 'root'))}</h4>"
            f"<p>{html.escape(str(v['hypothesis']))}</p>"
            f"<pre>{html.escape(diff_text)}</pre></div>"
        )

    ev_rows_html = []
    pack_items_html = []
    for ev in evidence_rows:
        validity = str(ev["validity"])
        badge_cls = "badge" if validity == "valid" else "badge badge-warn"
        payload = json.loads(ev["payload_json"])
        summary = json.loads(ev["summary_json"])
        ev_rows_html.append(
            f"<tr><td><code>{html.escape(str(ev['evidence_id']))}</code></td>"
            f"<td><code>{html.escape(str(ev['tool_name']))}</code></td>"
            f"<td>{html.escape(str(ev['version_id'] or '-'))}</td>"
            f"<td><span class='{badge_cls}'>{html.escape(validity)}</span></td>"
            f"<td><pre>{html.escape(json.dumps(summary, ensure_ascii=False))}</pre></td></tr>"
        )
        if ev["tool_name"] == "diagnose_diff" and payload.get("regression_pack_sha256"):
            pack_path = payload.get("pack_path") or "(in-memory pack)"
            sha = str(payload.get("regression_pack_sha256"))
            pack_items_html.append(
                f"<li><strong>{html.escape(str(ev['evidence_id']))}</strong>: "
                f"outcome=<code>{html.escape(str(payload.get('outcome')))}</code>, "
                f"stage=<code>{html.escape(str(payload.get('first_stage')))}</code>, "
                f"sha256=<code>{html.escape(sha[:16])}...</code>, "
                f"pack=<code>{html.escape(str(pack_path))}</code></li>"
            )

    call_rows_html = "".join(
        f"<tr><td>{c['seq']}</td><td><code>{html.escape(str(c['tool_name']))}</code></td>"
        f"<td>{html.escape(str(c['status']))}</td>"
        f"<td><code>{html.escape(str(c['evidence_id'] or '-'))}</code></td>"
        f"<td>{html.escape(str(c['reason']))}</td></tr>"
        for c in calls
    )
    exp_rows_html = "".join(
        f"<tr><td><code>{html.escape(str(e['experiment_id']))}</code></td>"
        f"<td>{html.escape(str(e['version_id']))}</td>"
        f"<td>{html.escape(str(e['window_label']))}</td>"
        f"<td>{html.escape(str(e['status']))}</td>"
        f"<td><pre>{html.escape(str(e['metrics_json']))}</pre></td></tr>"
        for e in experiments
    )

    packs_section = (
        f"<ul>{''.join(pack_items_html)}</ul>"
        if pack_items_html
        else "<p>No quarantine regression packs generated in this mission.</p>"
    )
    binding_info = (
        f"Dataset: <code>{html.escape(str(binding['dataset_id']))}</code> "
        f"(sha256=<code>{html.escape(str(binding['dataset_content_hash'])[:16])}...</code>)"
        if binding
        else f"Dataset: <code>{html.escape(spec.splits.dataset_id)}</code> (no persisted binding)"
    )
    llm_note = (
        f"Real LLM calls archived: <strong>{len(llm_calls)}</strong> "
        f"(tokens={usage.prompt_tokens}+{usage.completion_tokens}, "
        f"est_usd=${usage.estimated_cost_usd:.4f})"
        if llm_calls
        else (
            "Execution mode: Deterministic offline / scripted / recorded replay "
            "(0 external LLM calls)."
        )
    )

    status_cls = (
        "badge badge-warn"
        if status.value in {"blocked_by_engine", "budget_exhausted", "insufficient_evidence"}
        else "badge"
    )
    body = (
        f"<div class='card'>"
        f"<h2>Mission {html.escape(mission_id)} "
        f"<span class='{status_cls}'>{html.escape(status.value)}</span></h2>"
        f"<p><strong>Objective:</strong> {html.escape(spec.objective)}</p>"
        f"<p>{binding_info} · Protocol Hash: "
        f"<code>{html.escape(spec.protocol.protocol_hash()[:16])}...</code></p>"
        f"<p><strong>Execution Attribution:</strong> {llm_note}</p>"
        f"<p><strong>Next Step / Recovery:</strong> {html.escape(next_step)}</p>"
        "<div class='kpi-row'>"
        f"<div class='kpi'><small>Remaining Candidates</small><strong>{rem_candidates} / "
        f"{spec.budget.max_unique_candidates}</strong></div>"
        f"<div class='kpi'><small>Remaining Model Calls</small><strong>{rem_calls} / "
        f"{spec.budget.max_model_calls}</strong></div>"
        f"<div class='kpi'><small>Remaining Tool Calls</small><strong>{rem_tools} / "
        f"{spec.budget.max_tool_calls}</strong></div>"
        f"<div class='kpi'><small>Latest Decision</small><strong>"
        f"{html.escape(str(decision['decision_type'] if decision else 'in_progress'))}"
        f"</strong></div></div></div>"
        "<div class='grid'>"
        "<div class='card'><h3>Strategy Version Tree</h3>"
        "<table><thead><tr><th>Version</th><th>Parent</th><th>Hypothesis</th>"
        "<th>Hash</th><th>Warmup</th></tr></thead>"
        f"<tbody>{''.join(version_rows_html) or '<tr><td colspan=5>None</td></tr>'}"
        "</tbody></table></div>"
        "<div class='card'><h3>Parent-Child DSL Diff</h3>"
        f"{''.join(diff_cards_html) or '<p>No strategy versions submitted.</p>'}</div>"
        "</div>"
        "<div class='card'><h3>Experiments & Metrics</h3>"
        "<table><thead><tr><th>Experiment</th><th>Version</th><th>Window</th>"
        "<th>Status</th><th>Metrics</th></tr></thead>"
        f"<tbody>{exp_rows_html or '<tr><td colspan=5>No experiments recorded.</td></tr>'}"
        "</tbody></table></div>"
        "<div class='card'><h3>Evidence Chain & Validity</h3>"
        "<table><thead><tr><th>Evidence ID</th><th>Tool</th><th>Version</th>"
        "<th>Validity</th><th>Summary</th></tr></thead>"
        f"<tbody>{''.join(ev_rows_html) or '<tr><td colspan=5>No evidence recorded.</td></tr>'}"
        "</tbody></table></div>"
        f"<div class='card'><h3>Diagnostic Regression Packs</h3>{packs_section}</div>"
        "<div class='card'><h3>Tool Call Timeline</h3>"
        "<table><thead><tr><th>#</th><th>Tool</th><th>Status</th><th>Evidence</th>"
        f"<th>Reason</th></tr></thead><tbody>{call_rows_html}</tbody></table></div>"
        "<div class='card'><h3>Reliability Scorecard</h3>"
        f"<pre>{html.escape(scorecard.model_dump_json(indent=2))}</pre></div>"
    )
    return _page_shell(f"Research Report — {mission_id}", body)


def _read_oms_account_snapshot(oms_db_path: Path) -> dict[str, Any]:
    """Read-only SQLite snapshot of balances, OMS orders, and multi-source halt reasons."""
    if not oms_db_path.exists():
        return {"available": False, "balances": [], "orders": [], "halts": []}
    conn = sqlite3.connect(f"file:{oms_db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        balances = [
            dict(r)
            for r in conn.execute(
                "SELECT ccy, available, frozen FROM ledger_balances ORDER BY ccy ASC"
            ).fetchall()
        ]
        orders = [
            dict(r)
            for r in conn.execute(
                """
                SELECT cl_ord_id, ord_id, env, inst_id, side, price, qty, cum_fill_qty,
                       transport_state, venue_state, reserved_ccy, remaining_frozen, reserve_closed
                FROM oms_orders ORDER BY updated_ts_ms DESC
                """
            ).fetchall()
        ]
        halts = [
            dict(r)
            for r in conn.execute(
                """
                SELECT halt_id, account_id, env, source, instance_id, reason,
                       created_at_ms, cleared_at_ms, cleared_by, clear_note
                FROM halt_reasons ORDER BY created_at_ms DESC
                """
            ).fetchall()
        ]
        return {
            "available": True,
            "db_path": str(oms_db_path),
            "balances": balances,
            "orders": orders,
            "halts": halts,
            "active_halt_count": sum(1 for h in halts if h["cleared_at_ms"] is None),
        }
    finally:
        conn.close()


def create_app(
    db_path: str | Path,
    *,
    oms_db_path: str | Path | None = None,
) -> FastAPI:
    """Build read-only FastAPI workbench backed by SQLiteHarnessStore (+ optional OMS DB)."""
    app = FastAPI(
        title="OKX Quant Agent Harness Workbench",
        description="Read-only research missions, DSL diffs, evidence lineage, and OMS viewer.",
    )
    resolved_db = Path(db_path)
    resolved_oms_db = Path(oms_db_path) if oms_db_path is not None else None

    def _open_store() -> SQLiteHarnessStore:
        return SQLiteHarnessStore(resolved_db)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "read_only": True,
            "db_path": str(resolved_db),
            "oms_db_configured": resolved_oms_db is not None,
        }

    @app.get("/api/missions")
    def api_missions() -> dict[str, Any]:
        store = _open_store()
        try:
            rows = store.list_missions()
            items = [
                {
                    "mission_id": r["mission_id"],
                    "status": r["status"],
                    "protocol_hash": r["protocol_hash"],
                    "budget_usage": json.loads(r["budget_usage_json"]),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]
            return {"missions": items}
        finally:
            store.close()

    @app.get("/api/missions/{mission_id}")
    def api_mission_detail(mission_id: str) -> dict[str, Any]:
        store = _open_store()
        try:
            try:
                spec, status, usage = store.get_mission(mission_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail=f"Mission {mission_id} not found"
                ) from exc
            runner = HarnessRunner(store)
            scorecard = runner.build_reliability_scorecard(mission_id)
            versions = store.list_strategy_versions(mission_id)
            calls = store.list_tool_calls(mission_id)
            experiments = store.list_experiments(mission_id)
            evidence_rows = store.list_evidence(mission_id)
            decision = store.get_latest_decision(mission_id)
            binding = store.get_mission_binding(mission_id)
            return {
                "mission": spec.model_dump(mode="json"),
                "status": status.value,
                "budget_usage": usage.model_dump(mode="json"),
                "dataset_binding": binding,
                "reliability_scorecard": scorecard.model_dump(mode="json"),
                "versions": versions,
                "experiments": experiments,
                "evidence": [
                    {
                        "evidence_id": e["evidence_id"],
                        "tool_name": e["tool_name"],
                        "version_id": e["version_id"],
                        "validity": e["validity"],
                        "invalidation_reason": e["invalidation_reason"],
                        "summary": json.loads(e["summary_json"]),
                    }
                    for e in evidence_rows
                ],
                "tool_calls": calls,
                "latest_decision": decision,
            }
        finally:
            store.close()

    @app.get("/api/missions/{mission_id}/evidence/{evidence_id}")
    def api_evidence_detail(mission_id: str, evidence_id: str) -> dict[str, Any]:
        store = _open_store()
        try:
            row = store.get_evidence(mission_id, evidence_id)
            if row is None:
                raise HTTPException(status_code=404, detail=f"Evidence {evidence_id} not found")
            return {
                "evidence_id": row["evidence_id"],
                "mission_id": row["mission_id"],
                "tool_name": row["tool_name"],
                "version_id": row["version_id"],
                "validity": row["validity"],
                "invalidation_reason": row["invalidation_reason"],
                "summary": json.loads(row["summary_json"]),
                "payload": json.loads(row["payload_json"]),
            }
        finally:
            store.close()

    @app.get("/api/missions/{mission_id}/versions/{version_id}")
    def api_strategy_card(mission_id: str, version_id: str) -> dict[str, Any]:
        store = _open_store()
        try:
            row = store.get_strategy_version(version_id)
            if row is None or row["mission_id"] != mission_id:
                raise HTTPException(status_code=404, detail=f"Version {version_id} not found")
            child_spec = json.loads(row["spec_json"])
            parent_spec: dict[str, Any] | None = None
            if row["parent_version_id"]:
                prow = store.get_strategy_version(str(row["parent_version_id"]))
                if prow is not None:
                    parent_spec = json.loads(prow["spec_json"])
            parent_diff = compute_spec_diff(parent_spec, child_spec)
            exps = store.list_experiments(mission_id, version_id=version_id)
            ev_rows = store.list_evidence(mission_id, version_id=version_id)
            return {
                "version_id": row["version_id"],
                "mission_id": row["mission_id"],
                "parent_version_id": row["parent_version_id"],
                "parent_diff": parent_diff,
                "canonical_hash": row["canonical_hash"],
                "hypothesis": row["hypothesis"],
                "spec": child_spec,
                "complexity": json.loads(row["complexity_json"]),
                "warmup_bars": row["warmup_bars"],
                "experiments": [
                    {
                        "experiment_id": e["experiment_id"],
                        "window": e["window_label"],
                        "status": e["status"],
                        "metrics": json.loads(e["metrics_json"]),
                        "normalized_output_hash": e["normalized_output_hash"],
                    }
                    for e in exps
                ],
                "evidence": [
                    {
                        "evidence_id": e["evidence_id"],
                        "tool_name": e["tool_name"],
                        "validity": e["validity"],
                        "summary": json.loads(e["summary_json"]),
                    }
                    for e in ev_rows
                ],
                "replay_command": f"okxq backtest --strategy {version_id}.json --stress",
            }
        finally:
            store.close()

    @app.get("/api/accounts")
    def api_accounts() -> dict[str, Any]:
        if resolved_oms_db is None:
            return {
                "available": False,
                "note": "Start UI with --oms-db <oms.sqlite> to inspect trading account state.",
                "balances": [],
                "orders": [],
                "halts": [],
                "active_halt_count": 0,
            }
        return _read_oms_account_snapshot(resolved_oms_db)

    @app.get("/", response_class=HTMLResponse)
    def page_home() -> str:
        data = api_missions()["missions"]
        rows_html = "".join(
            f"<tr><td><a href='/missions/{html.escape(m['mission_id'])}'>"
            f"{html.escape(m['mission_id'])}</a></td>"
            f"<td><span class='badge'>{html.escape(m['status'])}</span></td>"
            f"<td>{m['budget_usage'].get('unique_candidates', 0)} candidates / "
            f"{m['budget_usage'].get('model_calls', 0)} model calls / "
            f"{m['budget_usage'].get('tool_calls', 0)} tool actions</td>"
            f"<td>{html.escape(m['updated_at'])}</td></tr>"
            for m in data
        )
        if not rows_html:
            rows_html = "<tr><td colspan='4'>No missions persisted yet.</td></tr>"
        body = (
            "<div class='card'><h2>Research Missions</h2>"
            "<table><thead><tr><th>Mission</th><th>Status</th><th>Budget Used</th>"
            f"<th>Updated</th></tr></thead><tbody>{rows_html}</tbody></table></div>"
        )
        return _page_shell(
            "OKX Quant Agent Harness — Workbench",
            body,
            show_accounts_nav=True,
        )

    @app.get("/missions/{mission_id}", response_class=HTMLResponse)
    def page_mission(mission_id: str) -> str:
        store = _open_store()
        try:
            try:
                return render_mission_report_html(store, mission_id)
            except KeyError as exc:
                raise HTTPException(
                    status_code=404, detail=f"Mission {mission_id} not found"
                ) from exc
        finally:
            store.close()

    @app.get("/missions/{mission_id}/versions/{version_id}", response_class=HTMLResponse)
    def page_strategy_card(mission_id: str, version_id: str) -> str:
        card = api_strategy_card(mission_id, version_id)
        diff_block = (
            f"<h3>Parent Rule Diff (vs {html.escape(str(card['parent_version_id']))})</h3>"
            f"<pre>{html.escape(json.dumps(card['parent_diff'], indent=2, ensure_ascii=False))}"
            "</pre>"
            if card["parent_version_id"]
            else ""
        )
        body = (
            f"<p><a href='/missions/{html.escape(mission_id)}'>← Back to Mission "
            f"{html.escape(mission_id)}</a></p>"
            f"<div class='card'><h2>Strategy Card: {html.escape(version_id)}</h2>"
            f"<p><strong>Hypothesis:</strong> {html.escape(card['hypothesis'])}</p>"
            f"<p><strong>Canonical Hash:</strong> "
            f"<code>{html.escape(card['canonical_hash'])}</code></p>"
            f"<p><strong>Replay Command:</strong> "
            f"<code>{html.escape(card['replay_command'])}</code></p>"
            f"{diff_block}"
            "<h3>DSL Specification</h3>"
            f"<pre>{html.escape(json.dumps(card['spec'], indent=2, ensure_ascii=False))}</pre>"
            "<h3>Recorded Experiments</h3>"
            f"<pre>{html.escape(json.dumps(card['experiments'], indent=2, ensure_ascii=False))}"
            "</pre>"
            "<h3>Supporting Evidence</h3>"
            f"<pre>{html.escape(json.dumps(card['evidence'], indent=2, ensure_ascii=False))}"
            "</pre>"
            "</div>"
        )
        return _page_shell(
            f"Strategy Card {version_id}",
            body,
            show_accounts_nav=True,
        )

    @app.get("/accounts", response_class=HTMLResponse)
    def page_accounts() -> str:
        snap = api_accounts()
        if not snap["available"]:
            body = (
                "<div class='card'><h2>Trading Accounts (Read-Only)</h2>"
                f"<p>{html.escape(str(snap.get('note', 'No OMS SQLite database attached.')))}</p>"
                "</div>"
            )
            return _page_shell("Trading Accounts", body, show_accounts_nav=True)

        bal_rows = "".join(
            f"<tr><td><strong>{html.escape(str(b['ccy']))}</strong></td>"
            f"<td>{html.escape(str(b['available']))}</td>"
            f"<td>{html.escape(str(b['frozen']))}</td></tr>"
            for b in snap["balances"]
        )
        halt_rows = "".join(
            f"<tr><td><code>{html.escape(str(h['source']))}</code></td>"
            f"<td><code>{html.escape(str(h['instance_id']))}</code></td>"
            f"<td>{html.escape(str(h['reason']))}</td>"
            f"<td><span class='{'badge badge-warn' if h['cleared_at_ms'] is None else 'badge'}'>"
            f"{'ACTIVE' if h['cleared_at_ms'] is None else 'CLEARED'}</span></td></tr>"
            for h in snap["halts"]
        )
        ord_rows = "".join(
            f"<tr><td><code>{html.escape(str(o['cl_ord_id']))}</code></td>"
            f"<td>{html.escape(str(o['inst_id']))}</td>"
            f"<td>{html.escape(str(o['side']))}</td>"
            f"<td>{html.escape(str(o['qty']))}</td>"
            f"<td>{html.escape(str(o['cum_fill_qty']))}</td>"
            f"<td>{html.escape(str(o['venue_state']))}</td>"
            f"<td>{html.escape(str(o['remaining_frozen']))}</td></tr>"
            for o in snap["orders"]
        )
        body = (
            "<div class='card'><h2>Trading Account State (Read-Only)</h2>"
            f"<p>OMS DB: <code>{html.escape(str(snap['db_path']))}</code> · "
            f"Active Halts: <strong>{snap['active_halt_count']}</strong></p>"
            "<h3>Balances</h3>"
            "<table><thead><tr><th>Currency</th><th>Available</th><th>Frozen</th></tr></thead>"
            f"<tbody>{bal_rows or '<tr><td colspan=3>No balances</td></tr>'}</tbody></table>"
            "<h3>Multi-Source Halt Reasons</h3>"
            "<table><thead><tr><th>Source</th><th>Instance</th><th>Reason</th>"
            f"<th>State</th></tr></thead><tbody>"
            f"{halt_rows or '<tr><td colspan=4>No halts recorded</td></tr>'}</tbody></table>"
            "<h3>OMS Orders</h3>"
            "<table><thead><tr><th>clOrdId</th><th>Inst</th><th>Side</th><th>Qty</th>"
            "<th>Filled</th><th>Venue State</th><th>Remaining Frozen</th></tr></thead>"
            f"<tbody>{ord_rows or '<tr><td colspan=7>No orders</td></tr>'}</tbody></table></div>"
        )
        return _page_shell("Trading Accounts", body, show_accounts_nav=True)

    return app
