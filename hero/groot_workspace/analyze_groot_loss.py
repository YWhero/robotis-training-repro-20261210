#!/usr/bin/env python3
"""Read-only GR00T/Hugging Face checkpoint loss analyzer.

The analyzer never modifies checkpoint contents.  It recursively reads
trainer_state.json files and writes CSV, JSON, PNG, and a multi-page PDF to a
separate output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - handled with a useful CLI error
    Image = ImageDraw = ImageFont = None


@dataclass(frozen=True)
class Point:
    step: int
    loss: float
    grad_norm: float | None = None
    learning_rate: float | None = None


@dataclass
class Run:
    name: str
    path: Path
    points: list[Point]
    state_files: list[Path]


COLORS = [
    "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
    "#0891b2", "#db2777", "#4f46e5",
]
BG = "#ffffff"
GRID = "#d8dee9"
TEXT = "#172033"
MUTED = "#64748b"


def finite_number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def discover_states(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.name == "trainer_state.json" else []
    return sorted(root.rglob("trainer_state.json")) if root.is_dir() else []


def load_run(name: str, root: Path) -> Run:
    state_files = discover_states(root)
    by_step: dict[int, Point] = {}
    warnings: list[str] = []
    for state_file in state_files:
        try:
            with state_file.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"건너뜀: {state_file} ({exc})")
            continue
        history = state.get("log_history", [])
        if not isinstance(history, list):
            warnings.append(f"건너뜀: {state_file} (log_history가 배열이 아님)")
            continue
        for item in history:
            if not isinstance(item, dict):
                continue
            loss = finite_number(item.get("loss"))
            step_value = finite_number(item.get("step"))
            if loss is None or step_value is None:
                continue
            step = int(step_value)
            if step < 0:
                continue
            by_step[step] = Point(
                step=step,
                loss=loss,
                grad_norm=finite_number(item.get("grad_norm")),
                learning_rate=finite_number(item.get("learning_rate")),
            )
    for warning in warnings:
        print(f"[경고] {name}: {warning}", file=sys.stderr)
    return Run(name=name, path=root, points=sorted(by_step.values(), key=lambda p: p.step), state_files=state_files)


def moving_average(values: list[float], window: int) -> list[float]:
    window = max(1, window)
    result: list[float] = []
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        result.append(total / min(index + 1, window))
    return result


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def run_summary(run: Run, window: int) -> dict[str, object]:
    points = run.points
    if not points:
        return {"name": run.name, "path": str(run.path), "point_count": 0}
    losses = [p.loss for p in points]
    smoothed = moving_average(losses, window)
    tail_size = min(window, len(losses))
    first_mean = statistics.fmean(losses[:tail_size])
    recent_mean = statistics.fmean(losses[-tail_size:])
    improvement = ((first_mean - recent_mean) / first_mean * 100.0) if first_mean else math.nan
    grad_values = [p.grad_norm for p in points if p.grad_norm is not None]
    return {
        "name": run.name,
        "path": str(run.path),
        "state_file_count": len(run.state_files),
        "point_count": len(points),
        "first_step": points[0].step,
        "last_step": points[-1].step,
        "first_loss": losses[0],
        "latest_loss": losses[-1],
        "minimum_loss": min(losses),
        "minimum_loss_step": points[losses.index(min(losses))].step,
        "recent_mean_loss": recent_mean,
        "recent_median_loss": statistics.median(losses[-tail_size:]),
        "recent_smoothed_loss": smoothed[-1],
        "overall_improvement_percent": improvement,
        "loss_p95": percentile(losses, 0.95),
        "latest_learning_rate": points[-1].learning_rate,
        "maximum_grad_norm": max(grad_values) if grad_values else None,
        "non_finite_points": 0,
    }


def safe_name(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in name)
    return cleaned.strip("_") or "run"


def write_csv(run: Run, output_dir: Path, window: int) -> Path:
    path = output_dir / f"{safe_name(run.name)}_metrics.csv"
    smooth = moving_average([p.loss for p in run.points], window)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "step", "loss", f"loss_ma_{window}", "grad_norm", "learning_rate"])
        for point, averaged in zip(run.points, smooth):
            writer.writerow([run.name, point.step, point.loss, averaged, point.grad_norm, point.learning_rate])
    return path


def get_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def compact(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000 or (magnitude and magnitude < 0.001):
        return f"{value:.2e}"
    if magnitude >= 1000:
        return f"{value / 1000:.1f}k"
    if magnitude >= 10:
        return f"{value:.1f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def new_page(title: str, subtitle: str = ""):
    image = Image.new("RGB", (1600, 1000), BG)
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), title, fill=TEXT, font=get_font(34, bold=True))
    if subtitle:
        draw.text((72, 92), subtitle, fill=MUTED, font=get_font(18))
    return image, draw


def chart(
    draw,
    bounds: tuple[int, int, int, int],
    series: list[tuple[str, list[tuple[float, float]], str]],
    title: str,
    x_label: str,
    y_label: str,
    log_y: bool = False,
) -> None:
    left, top, right, bottom = bounds
    draw.text((left, top - 43), title, fill=TEXT, font=get_font(24, bold=True))
    all_points = [point for _, points, _ in series for point in points if math.isfinite(point[0]) and math.isfinite(point[1]) and (point[1] > 0 or not log_y)]
    if not all_points:
        draw.rectangle(bounds, outline=GRID, width=2)
        draw.text((left + 30, top + 30), "No data", fill=MUTED, font=get_font(20))
        return
    x_values = [p[0] for p in all_points]
    raw_y = [p[1] for p in all_points]
    y_values = [math.log10(v) for v in raw_y] if log_y else raw_y
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    if x_min == x_max:
        x_max = x_min + 1
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    y_pad = (y_max - y_min) * 0.06
    y_min -= y_pad
    y_max += y_pad
    plot_left, plot_top, plot_right, plot_bottom = left + 100, top + 25, right - 30, bottom - 75
    for index in range(6):
        ratio = index / 5
        y_pixel = plot_bottom - ratio * (plot_bottom - plot_top)
        draw.line((plot_left, y_pixel, plot_right, y_pixel), fill=GRID, width=1)
        transformed = y_min + ratio * (y_max - y_min)
        label_value = 10 ** transformed if log_y else transformed
        draw.text((left, y_pixel - 10), compact(label_value), fill=MUTED, font=get_font(15))
    for index in range(6):
        ratio = index / 5
        x_pixel = plot_left + ratio * (plot_right - plot_left)
        draw.line((x_pixel, plot_top, x_pixel, plot_bottom), fill=GRID, width=1)
        draw.text((x_pixel - 24, plot_bottom + 12), compact(x_min + ratio * (x_max - x_min)), fill=MUTED, font=get_font(15))
    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=TEXT, width=2)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=TEXT, width=2)
    for label, points, color in series:
        mapped = []
        for x_value, raw_value in points:
            if not math.isfinite(x_value) or not math.isfinite(raw_value) or (log_y and raw_value <= 0):
                continue
            y_value = math.log10(raw_value) if log_y else raw_value
            x_pixel = plot_left + (x_value - x_min) / (x_max - x_min) * (plot_right - plot_left)
            y_pixel = plot_bottom - (y_value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)
            mapped.append((x_pixel, y_pixel))
        if len(mapped) > 1:
            draw.line(mapped, fill=color, width=4, joint="curve")
        elif mapped:
            x_pixel, y_pixel = mapped[0]
            draw.ellipse((x_pixel - 3, y_pixel - 3, x_pixel + 3, y_pixel + 3), fill=color)
    draw.text(((plot_left + plot_right) // 2 - 30, bottom - 34), x_label, fill=TEXT, font=get_font(17))
    draw.text((left, top - 13), y_label + (" (log)" if log_y else ""), fill=MUTED, font=get_font(16))
    legend_x = plot_right - 260
    for index, (label, _, color) in enumerate(series):
        legend_y = plot_top + 8 + index * 25
        draw.line((legend_x, legend_y + 8, legend_x + 28, legend_y + 8), fill=color, width=5)
        draw.text((legend_x + 37, legend_y), label[:25], fill=TEXT, font=get_font(15))


def summary_page(runs: list[Run], summaries: list[dict[str, object]], window: int):
    image, draw = new_page("GR00T Training Loss Report", f"Read-only checkpoint analysis | moving average window: {window} points")
    y = 155
    headers = ["Run", "Step range", "Points", "Latest", "Recent mean", "Minimum", "Improvement"]
    widths = [320, 220, 110, 150, 170, 150, 170]
    x_positions = [70]
    for width in widths[:-1]:
        x_positions.append(x_positions[-1] + width)
    draw.rectangle((60, y - 15, 1540, y + 38), fill="#eef2ff")
    for x, header in zip(x_positions, headers):
        draw.text((x, y), header, fill=TEXT, font=get_font(17, bold=True))
    y += 65
    for summary in summaries:
        if not summary.get("point_count"):
            row = [str(summary["name"]), "-", "0", "-", "-", "-", "-"]
        else:
            row = [
                str(summary["name"]),
                f"{summary['first_step']:,}–{summary['last_step']:,}",
                f"{summary['point_count']:,}",
                compact(float(summary["latest_loss"])),
                compact(float(summary["recent_mean_loss"])),
                compact(float(summary["minimum_loss"])),
                f"{float(summary['overall_improvement_percent']):.1f}%",
            ]
        for x, value in zip(x_positions, row):
            draw.text((x, y), value[:31], fill=TEXT, font=get_font(17))
        draw.line((60, y + 34, 1540, y + 34), fill=GRID, width=1)
        y += 58
    y += 30
    draw.text((70, y), "Interpretation notes", fill=TEXT, font=get_font(24, bold=True))
    notes = [
        "• Loss is the masked flow-matching action MSE recorded by the trainer.",
        "• Compare runs at the same step and under the same data/batch configuration.",
        "• A falling train loss indicates fitting progress, not validation or rollout success.",
        "• Spikes are diagnostic signals; inspect repeated trends rather than isolated points.",
    ]
    for note in notes:
        y += 42
        draw.text((85, y), note, fill=TEXT, font=get_font(19))
    return image


def build_report(runs: list[Run], summaries: list[dict[str, object]], output_dir: Path, window: int) -> tuple[Path, list[Path]]:
    pages = [summary_page(runs, summaries, window)]
    valid_runs = [run for run in runs if run.points]
    comparison_series = []
    for index, run in enumerate(valid_runs):
        smooth = moving_average([p.loss for p in run.points], window)
        comparison_series.append((run.name, list(zip([p.step for p in run.points], smooth)), COLORS[index % len(COLORS)]))
    if comparison_series:
        image, draw = new_page("Run Comparison", "Smoothed loss at recorded training steps")
        chart(draw, (60, 170, 1540, 920), comparison_series, "Smoothed training loss", "step", "loss", log_y=True)
        pages.append(image)
    for index, run in enumerate(valid_runs):
        color = COLORS[index % len(COLORS)]
        steps = [p.step for p in run.points]
        losses = [p.loss for p in run.points]
        smooth = moving_average(losses, window)
        image, draw = new_page(run.name, str(run.path))
        chart(
            draw, (60, 175, 780, 570),
            [("raw", list(zip(steps, losses)), "#bfdbfe"), (f"MA {window}", list(zip(steps, smooth)), color)],
            "Loss curve", "step", "loss",
        )
        chart(
            draw, (820, 175, 1540, 570),
            [(f"MA {window}", list(zip(steps, smooth)), color)],
            "Loss curve (log scale)", "step", "loss", log_y=True,
        )
        grad_points = [(p.step, p.grad_norm) for p in run.points if p.grad_norm is not None]
        lr_points = [(p.step, p.learning_rate) for p in run.points if p.learning_rate is not None and p.learning_rate > 0]
        chart(draw, (60, 650, 780, 960), [("grad norm", grad_points, "#ea580c")], "Gradient norm", "step", "grad norm")
        chart(draw, (820, 650, 1540, 960), [("learning rate", lr_points, "#16a34a")], "Learning-rate schedule", "step", "learning rate")
        pages.append(image)
    png_paths: list[Path] = []
    for index, page in enumerate(pages, start=1):
        png_path = output_dir / f"report_page_{index:02d}.png"
        page.save(png_path, "PNG")
        png_paths.append(png_path)
    pdf_path = output_dir / "groot_loss_report.pdf"
    pages[0].save(pdf_path, "PDF", save_all=True, append_images=pages[1:], resolution=150.0)
    return pdf_path, png_paths


def parse_run_specs(specs: list[str], checkpoint_dirs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--run 값은 NAME=PATH 형식이어야 합니다: {spec}")
        name, path = spec.split("=", 1)
        if not name.strip() or not path.strip():
            raise ValueError(f"--run 값은 NAME=PATH 형식이어야 합니다: {spec}")
        parsed.append((name.strip(), Path(path).expanduser().resolve()))
    for value in checkpoint_dirs:
        path = Path(value).expanduser().resolve()
        parsed.append((path.name or "run", path))
    return parsed


def print_summary(summaries: list[dict[str, object]], output_dir: Path, window: int) -> None:
    print("\nGR00T loss 분석 요약")
    print("=" * 76)
    for summary in summaries:
        print(f"\n[{summary['name']}] {summary['path']}")
        if not summary.get("point_count"):
            print("  유효한 loss 기록이 없습니다.")
            continue
        print(f"  step 범위       : {summary['first_step']:,} -> {summary['last_step']:,}")
        print(f"  loss 포인트     : {summary['point_count']:,}")
        print(f"  최신 loss       : {summary['latest_loss']:.6g}")
        print(f"  최근 평균({window}) : {summary['recent_mean_loss']:.6g}")
        print(f"  최소 loss       : {summary['minimum_loss']:.6g} (step {summary['minimum_loss_step']:,})")
        print(f"  초반 대비 개선  : {summary['overall_improvement_percent']:.2f}%")
        if summary.get("maximum_grad_norm") is not None:
            print(f"  최대 grad norm  : {summary['maximum_grad_norm']:.6g}")
    print("\n생성 위치")
    print(f"  {output_dir}")
    print("  PDF: groot_loss_report.pdf")
    print("  데이터: *_metrics.csv, summary.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GR00T/Hugging Face trainer_state.json loss 분석 및 PDF 시각화",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH", help="이름과 체크포인트 경로. 여러 번 지정 가능")
    parser.add_argument("--checkpoint-dir", action="append", default=[], metavar="PATH", help="단일/복수 체크포인트 루트 경로")
    parser.add_argument("--output-dir", default="loss_analysis", help="분석 결과를 저장할 별도 디렉터리")
    parser.add_argument("--window", type=int, default=50, help="이동평균 및 최근 통계 포인트 수")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if Image is None:
        print("오류: PDF/PNG 생성을 위해 Pillow가 필요합니다: pip install Pillow", file=sys.stderr)
        return 2
    if args.window < 1:
        print("오류: --window는 1 이상이어야 합니다.", file=sys.stderr)
        return 2
    try:
        specs = parse_run_specs(args.run, args.checkpoint_dir)
    except ValueError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    if not specs:
        print("오류: --run NAME=PATH 또는 --checkpoint-dir PATH를 하나 이상 지정하세요.", file=sys.stderr)
        return 2
    missing = [str(path) for _, path in specs if not path.exists()]
    if missing:
        print("오류: 존재하지 않는 경로:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    runs = [load_run(name, path) for name, path in specs]
    if not any(run.points for run in runs):
        print("오류: 지정한 경로에서 유효한 loss 기록을 찾지 못했습니다.", file=sys.stderr)
        return 1
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = [run_summary(run, args.window) for run in runs]
    for run in runs:
        if run.points:
            write_csv(run, output_dir, args.window)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump({"moving_average_window": args.window, "runs": summaries}, handle, indent=2, ensure_ascii=False)
    build_report(runs, summaries, output_dir, args.window)
    print_summary(summaries, output_dir, args.window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
