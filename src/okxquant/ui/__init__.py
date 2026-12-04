"""Read-only FastAPI research workbench UI (missions, DSL diffs, evidence, accounts)."""

from okxquant.ui.app import compute_spec_diff, create_app, render_mission_report_html

__all__ = ["compute_spec_diff", "create_app", "render_mission_report_html"]
