"""Inject exported MLP weights and benchmark summary into docs/index.html."""

from __future__ import annotations

import json
import re
from pathlib import Path


def sync_weights_to_web(
    model_path: Path,
    benchmark_path: Path,
    html_path: Path,
) -> None:
    """Replace embedded JSON payloads inside docs/index.html with live trained artifacts."""
    html = html_path.read_text(encoding="utf-8")
    model_json = json.dumps(json.loads(model_path.read_text(encoding="utf-8")), separators=(",", ":"))
    bench_json = json.dumps(json.loads(benchmark_path.read_text(encoding="utf-8")), separators=(",", ":"))

    html_new, n1 = re.subn(
        r"(/\*__MODEL_START__\*/).*?(/\*__MODEL_END__\*/)",
        rf"\1{model_json}\2",
        html,
        flags=re.DOTALL,
    )
    html_new, n2 = re.subn(
        r"(/\*__BENCH_START__\*/).*?(/\*__BENCH_END__\*/)",
        rf"\1{bench_json}\2",
        html_new,
        flags=re.DOTALL,
    )
    if n1 != 1 or n2 != 1:
        raise ValueError(f"Expected embedded JSON markers in {html_path} (found model={n1}, bench={n2})")
    html_path.write_text(html_new, encoding="utf-8")
