"""Editing agent: a smolagents ToolCallingAgent over the deterministic edit tools.

The agent never measures or judges footage itself. It can only read coverage,
choose among takes the pipeline already scored, and export the OTIO timeline,
so everything it does is traceable to the deterministic pipeline.

Model: qwen3:8b via Ollama (LiteLLM). Set DEJAVIEW_AGENT_MODEL to change it.
"""

from __future__ import annotations

import json
import os
import time

from ..store import Project

AGENT_MODEL = os.environ.get("DEJAVIEW_AGENT_MODEL", "ollama_chat/qwen3:8b")
OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

INSTRUCTIONS = (
    "You are the editing assistant in Déjà View, a script-supervisor tool for solo filmmakers. "
    "Each storyboard panel has takes that were already checked against it (status pass / fail / uncertain / kept, "
    "and a match score 0-1). Use the tools to answer questions about coverage and to assemble a rough cut: "
    "the rough cut places the best take of each panel in storyboard order. Never invent take ids or panels; "
    "only use ids returned by tools. Keep the final answer short and concrete (panel numbers, take ids, file path). "
    "/no_think"  # qwen3 soft switch: skip the long reasoning trace (latency)
)


def make_tools(p: Project):
    from smolagents import tool

    from ..edit.otio_export import export_otio
    from ..pipeline import coverage

    def _results():
        return p.results()

    @tool
    def get_coverage() -> str:
        """Returns, for every storyboard panel, the number of takes, the best take id, its status and match score,
        and whether the panel is covered (has a passing or kept take). Output is JSON."""
        cov = coverage(p.panels(), _results())
        specs = {s.panel: s for s in p.panels()}
        for c in cov:
            c["notes"] = specs[c["panel"]].notes
        return json.dumps(cov)

    @tool
    def list_takes(panel: int) -> str:
        """Lists every take assigned to one panel with status, match score, kept flag and the suggested fix. JSON.

        Args:
            panel: the storyboard panel number (1-based).
        """
        rows = [{"take_id": r.take_id, "status": r.status, "match": r.match, "kept": r.kept, "fix": r.fix}
                for r in _results() if r.panel == panel]
        return json.dumps(sorted(rows, key=lambda r: -r["match"]))

    @tool
    def pick_best_take(panel: int, take_id: str) -> str:
        """Forces a specific take to be used for a panel in the rough cut (marks it 'kept' and assigns it to the panel).

        Args:
            panel: the storyboard panel number.
            take_id: id of a take returned by list_takes or get_coverage.
        """
        if not p.has_take(take_id):
            return f"error: no take {take_id}"
        if p.panel(panel) is None:
            return f"error: no panel {panel}"
        p.set_take(take_id, panel_override=panel, kept=True)
        from ..api.app import recheck  # re-score so coverage reflects the choice

        recheck(p)
        p.log("agent_pick", panel=panel, take_id=take_id)
        return f"take {take_id} will be used for panel {panel}"

    @tool
    def export_timeline(include_uncertain: bool = True, trim_to_plan: bool = False) -> str:
        """Exports the rough cut (best take per panel, storyboard order) as an .otio file that DaVinci Resolve can import.
        Panels without a usable take become gaps with a red marker. Returns the file path.

        Args:
            include_uncertain: also use takes whose status is 'uncertain' when nothing better exists.
            trim_to_plan: trim each clip to the panel's planned duration.
        """
        out = p.dir / "exports" / f"{p.slug}_{time.strftime('%Y%m%d-%H%M%S')}.otio"
        export_otio(p.panels(), p.takes(), _results(), out, name=p.meta().get("name", p.slug),
                    include_uncertain=include_uncertain, trim_to_plan=trim_to_plan)
        p.log("export", path=str(out), by="agent")
        return str(out)

    return [get_coverage, list_takes, pick_best_take, export_timeline]


def run_editing_agent(p: Project, message: str, max_steps: int = 6) -> dict:
    from smolagents import LiteLLMModel, ToolCallingAgent

    model = LiteLLMModel(model_id=AGENT_MODEL, api_base=OLLAMA_BASE, num_ctx=8192, temperature=0)
    agent = ToolCallingAgent(tools=make_tools(p), model=model, instructions=INSTRUCTIONS, max_steps=max_steps,
                             verbosity_level=0)
    t = time.perf_counter()
    try:
        reply = agent.run(message)
    except Exception as e:  # surfaced to the UI rather than a 500
        reply = f"(agent error: {type(e).__name__}: {e})"
    steps = []
    for st in getattr(agent.memory, "steps", []):
        for tc in getattr(st, "tool_calls", None) or []:
            steps.append({"tool": tc.name, "arguments": tc.arguments,
                          "observation": (getattr(st, "observations", "") or "")[:500]})
    p.log("agent", message=message, reply=str(reply), n_steps=len(steps))
    return {"reply": str(reply), "steps": steps, "seconds": round(time.perf_counter() - t, 2)}
