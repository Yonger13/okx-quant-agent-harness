"""Read-only FastAPI workbench rendering missions, version trees, and strategy cards."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from okxquant.harness.runner import HarnessRunner
from okxquant.storage.sqlite_store import SQLiteHarnessStore


def _page_shell(title: str, body: str) -> str:
    safe_title = html.escape(title)
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{safe_title}</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:1080px;margin:24px auto;"
        "padding:0 18px;background:#f4f7f7;color:#17323b;line-height:1.6}"
        "header{background:#14313c;color:#fff;padding:18px 22px;"
        "border-radius:10px;margin-bottom:20px}"
        "a{color:#066a6c;text-decoration:none}a:hover{text-decoration:underline}"
        ".card{background:#fff;border:1px solid #d9e4e4;border-radius:10px;padding:16px 20px;"
        "margin-bottom:16px}"
        "table{width:100%;border-collapse:collapse;font-size:14px}"
        "th,td{padding:8px 10px;border-bottom:1px solid #e2ebeb;text-align:left;vertical-align:top}"
        "th{background:#21434a;color:#fff}"
        "pre{background:#152f3a;color:#eef6f5;padding:12px;border-radius:8px;overflow:auto;font-size:13px}"
        ".badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#e3f3f1;"
        "color:#0a5d58;font-size:12px;font-weight:600}"
        "</style></head><body>"
        f"<header><h1>{safe_title}</h1>"
        "<small>Read-only localhost workbench · No trading keys</small></header>"
        f"{body}</body></html>"
    )


def create_app(db_path: str | Path) -> FastAPI:
    """Build read-only FastAPI workbench backed by SQLiteHarnessStore."""
    app = FastAPI(
        title="OKX Quant Agent Harness Workbench",
        description="Read-only research missions, strategy cards, and evidence trace viewer.",
    )
    resolved_db = Path(db_path)

    def _open_store() -> SQLiteHarnessStore:
        return SQLiteHarnessStore(resolved_db)

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"status": "ok", "read_only": True, "db_path": str(resolved_db)}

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
            decision = store.get_latest_decision(mission_id)
            return {
                "mission": spec.model_dump(mode="json"),
                "status": status.value,
                "budget_usage": usage.model_dump(mode="json"),
                "reliability_scorecard": scorecard.model_dump(mode="json"),
                "versions": versions,
                "experiments": experiments,
                "tool_calls": calls,
                "latest_decision": decision,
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
            exps = store.list_experiments(mission_id, version_id=version_id)
            return {
                "version_id": row["version_id"],
                "mission_id": row["mission_id"],
                "parent_version_id": row["parent_version_id"],
                "canonical_hash": row["canonical_hash"],
                "hypothesis": row["hypothesis"],
                "spec": json.loads(row["spec_json"]),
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
                "replay_command": f"okxq backtest --strategy {version_id}.json --stress",
            }
        finally:
            store.close()

    @app.get("/", response_class=HTMLResponse)
    def page_home() -> str:
        data = api_missions()["missions"]
        rows_html = "".join(
            f"<tr><td><a href='/missions/{html.escape(m['mission_id'])}'>"
            f"{html.escape(m['mission_id'])}</a></td>"
            f"<td><span class='badge'>{html.escape(m['status'])}</span></td>"
            f"<td>{m['budget_usage'].get('unique_candidates', 0)} candidates / "
            f"{m['budget_usage'].get('model_calls', 0)} calls</td>"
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
        return _page_shell("OKX Quant Agent Harness — Workbench", body)

    @app.get("/missions/{mission_id}", response_class=HTMLResponse)
    def page_mission(mission_id: str) -> str:
        detail = api_mission_detail(mission_id)
        sc = detail["reliability_scorecard"]
        ver_rows = "".join(
            f"<tr><td><a href='/missions/{html.escape(mission_id)}/versions/"
            f"{html.escape(v['version_id'])}'>{html.escape(v['version_id'])}</a></td>"
            f"<td>{html.escape(str(v['parent_version_id'] or 'root'))}</td>"
            f"<td>{html.escape(v['hypothesis'])}</td>"
            f"<td>{v['warmup_bars']}</td></tr>"
            for v in detail["versions"]
        )
        call_rows = "".join(
            f"<tr><td>{c['seq']}</td><td><code>{html.escape(c['tool_name'])}</code></td>"
            f"<td>{html.escape(c['status'])}</td>"
            f"<td><code>{html.escape(str(c['evidence_id'] or '-'))}</code></td>"
            f"<td>{html.escape(c['reason'])}</td></tr>"
            for c in detail["tool_calls"]
        )
        body = (
            "<p><a href='/'>← Back to Missions</a></p>"
            f"<div class='card'><h2>Mission {html.escape(mission_id)} "
            f"<span class='badge'>{html.escape(detail['status'])}</span></h2>"
            f"<p>{html.escape(detail['mission']['objective'])}</p>"
            f"<pre>{html.escape(json.dumps(sc, indent=2, ensure_ascii=False))}</pre></div>"
            "<div class='card'><h3>Strategy Version Tree</h3>"
            "<table><thead><tr><th>Version</th><th>Parent</th><th>Hypothesis</th>"
            f"<th>Warmup</th></tr></thead><tbody>{ver_rows}</tbody></table></div>"
            "<div class='card'><h3>Tool Call & Evidence Timeline</h3>"
            "<table><thead><tr><th>#</th><th>Tool</th><th>Status</th><th>Evidence</th>"
            f"<th>Reason</th></tr></thead><tbody>{call_rows}</tbody></table></div>"
        )
        return _page_shell(f"Mission {mission_id}", body)

    @app.get("/missions/{mission_id}/versions/{version_id}", response_class=HTMLResponse)
    def page_strategy_card(mission_id: str, version_id: str) -> str:
        card = api_strategy_card(mission_id, version_id)
        body = (
            f"<p><a href='/missions/{html.escape(mission_id)}'>← Back to Mission "
            f"{html.escape(mission_id)}</a></p>"
            f"<div class='card'><h2>Strategy Card: {html.escape(version_id)}</h2>"
            f"<p><strong>Hypothesis:</strong> {html.escape(card['hypothesis'])}</p>"
            f"<p><strong>Canonical Hash:</strong> "
            f"<code>{html.escape(card['canonical_hash'])}</code></p>"
            f"<p><strong>Replay Command:</strong> "
            f"<code>{html.escape(card['replay_command'])}</code></p>"
            "<h3>DSL Specification</h3>"
            f"<pre>{html.escape(json.dumps(card['spec'], indent=2, ensure_ascii=False))}</pre>"
            "<h3>Recorded Experiments</h3>"
            f"<pre>{html.escape(json.dumps(card['experiments'], indent=2, ensure_ascii=False))}"
            "</pre>"
            "</div>"
        )
        return _page_shell(f"Strategy Card {version_id}", body)

    return app
