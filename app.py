#!/usr/bin/env python3
"""Gradio app for ranking uploaded candidate files."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

MPL_CONFIG_DIR = Path(tempfile.gettempdir()) / "redrob_matplotlib_config"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import gradio as gr

from solution.candidate_features import DEFAULT_AS_OF, build_candidate_overlay
from solution.integrity_checks import DEFAULT_KNOWLEDGE_BASE, IntegrityChecker
from solution.jd_parser import parse_jd
from solution.ranker import ScoreBreakdown, score_overlay, write_submission


ROOT = Path(__file__).resolve().parent
JD_PATH = ROOT / "India_runs_data_and_ai_challenge" / "job_description.docx"
SAMPLE_CANDIDATES_PATH = (
    ROOT / "India_runs_data_and_ai_challenge" / "sample_candidates.json"
)
OUTPUT_DIR = Path(tempfile.gettempdir()) / "redrob_gradio_outputs"
OUTPUT_TTL_SECONDS = 60 * 60
SAMPLE_LIMIT = 50
UPLOAD_LIMIT = 100
REQUIRED_CANDIDATE_KEYS = {
    "candidate_id",
    "profile",
    "career_history",
    "education",
    "skills",
    "redrob_signals",
}


@lru_cache(maxsize=1)
def requirement_spec() -> Any:
    return parse_jd(JD_PATH)


@lru_cache(maxsize=1)
def knowledge_base() -> dict[str, Any]:
    return json.loads(DEFAULT_KNOWLEDGE_BASE.read_text(encoding="utf-8"))


def cleanup_old_outputs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for path in OUTPUT_DIR.glob("submission_*.csv"):
        try:
            if now - path.stat().st_mtime > OUTPUT_TTL_SECONDS:
                path.unlink()
        except OSError:
            continue


def read_candidate_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"{path.name} is empty")

    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        candidates = read_jsonl_candidates(stripped, path.name)
    else:
        candidates = normalize_json_candidates(payload, path.name)

    validate_candidates(candidates, path.name)
    return candidates


def read_jsonl_candidates(text: str, source_name: str) -> list[dict[str, Any]]:
    candidates = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{source_name}:{line_number} is not valid JSON: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{source_name}:{line_number} must be a candidate object")
        candidates.append(payload)
    if not candidates:
        raise ValueError(f"{source_name} does not contain any JSONL records")
    return candidates


def normalize_json_candidates(payload: Any, source_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
        candidates = payload["candidates"]
    elif isinstance(payload, dict):
        candidates = [payload]
    else:
        raise ValueError(
            f"{source_name} must be a candidate object, a list, or an object with a candidates list"
        )

    for index, candidate in enumerate(candidates, 1):
        if not isinstance(candidate, dict):
            raise ValueError(f"{source_name} candidate #{index} must be an object")
    return candidates


def validate_candidates(candidates: list[dict[str, Any]], source_name: str) -> None:
    if not candidates:
        raise ValueError(f"{source_name} does not contain any candidates")

    seen_ids = set()
    for index, candidate in enumerate(candidates, 1):
        missing = sorted(REQUIRED_CANDIDATE_KEYS - set(candidate))
        if missing:
            raise ValueError(
                f"{source_name} candidate #{index} is missing: {', '.join(missing)}"
            )

        candidate_id = str(candidate.get("candidate_id") or "").strip()
        if not candidate_id:
            raise ValueError(f"{source_name} candidate #{index} has an empty candidate_id")
        if candidate_id in seen_ids:
            raise ValueError(f"{source_name} duplicates candidate_id {candidate_id}")
        seen_ids.add(candidate_id)


def rank_candidates(
    candidates: list[dict[str, Any]],
    limit: int,
) -> tuple[list[ScoreBreakdown], int, int]:
    checker = IntegrityChecker(knowledge_base(), DEFAULT_AS_OF)
    eligible: list[ScoreBreakdown] = []
    blocked_count = 0
    spec = requirement_spec()

    for index, candidate in enumerate(candidates, 1):
        candidate_id = str(candidate.get("candidate_id") or f"candidate #{index}")
        try:
            findings = checker.check(candidate)
            overlay = build_candidate_overlay(candidate, findings, DEFAULT_AS_OF)
            row = score_overlay(spec, overlay, candidate)
        except Exception as exc:
            raise ValueError(f"{candidate_id} could not be scored: {exc}") from exc

        if row.blocked:
            blocked_count += 1
        else:
            eligible.append(row)

    eligible.sort(key=lambda row: (-row.score, row.candidate_id))
    return eligible[:limit], len(eligible), blocked_count


def build_status(
    source_label: str,
    candidate_count: int,
    eligible_count: int,
    blocked_count: int,
    selected_count: int,
    limit: int,
    output_path: Path,
) -> str:
    lines = [
        f"Source: {source_label}",
        f"Candidates loaded: {candidate_count}",
        f"Eligible candidates: {eligible_count}",
        f"Blocked candidates: {blocked_count}",
        f"Rows written: {selected_count} of requested limit {limit}",
        f"Output file: {output_path.name}",
    ]
    if selected_count == 0:
        lines.append("Warning: no candidates passed the current hard gates.")
    elif selected_count < limit:
        lines.append("Note: fewer rows were written because fewer candidates passed the current hard gates.")
    return "\n".join(lines)


def run_ranking(candidate_file: str | None) -> tuple[str, str]:
    cleanup_old_outputs()

    if candidate_file:
        source_path = Path(candidate_file)
        source_label = source_path.name
        limit = UPLOAD_LIMIT
    else:
        source_path = SAMPLE_CANDIDATES_PATH
        source_label = "bundled sample candidates"
        limit = SAMPLE_LIMIT

    try:
        candidates = read_candidate_file(source_path)
        rows, eligible_count, blocked_count = rank_candidates(candidates, limit)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    output_path = OUTPUT_DIR / f"submission_{uuid.uuid4().hex}.csv"
    write_submission(rows, output_path)
    status = build_status(
        source_label=source_label,
        candidate_count=len(candidates),
        eligible_count=eligible_count,
        blocked_count=blocked_count,
        selected_count=len(rows),
        limit=limit,
        output_path=output_path,
    )
    return status, str(output_path)


cleanup_old_outputs()

with gr.Blocks(title="Redrob Candidate Ranker") as demo:
    gr.Markdown("# Redrob Candidate Ranker")
    candidate_file = gr.File(
        label="Candidate JSON or JSONL",
        file_types=[".json", ".jsonl"],
        type="filepath",
    )
    run_button = gr.Button("Run Ranking", variant="primary")
    status = gr.Textbox(label="Status", lines=7)
    output_csv = gr.File(label="Download CSV")

    run_button.click(
        fn=run_ranking,
        inputs=candidate_file,
        outputs=[status, output_csv],
    )


if __name__ == "__main__":
    demo.launch(
        allowed_paths=[str(OUTPUT_DIR)],
        max_file_size="25mb",
        show_error=True,
    )
