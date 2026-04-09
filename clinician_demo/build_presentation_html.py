import argparse
import csv
import html
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build a single HTML presentation for a clinician demo package")
    p.add_argument("--package_dir", type=str, default="results/clinician_demo")
    p.add_argument("--title", type=str, default="QAQA / DTW Clinician Presentation")
    return p.parse_args()


def read_case_rows(package_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    csv_path = package_dir / "case_table.csv"
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))
    return rows


def rel_path(base: Path, target: Path) -> str:
    return target.relative_to(base).as_posix()


def load_summary(case_dir: Path) -> str:
    summary_path = case_dir / "summary.md"
    if not summary_path.exists():
        return ""
    lines = summary_path.read_text(encoding="utf-8").splitlines()
    useful = []
    for line in lines:
        if line.startswith("## "):
            break
        useful.append(line)
    return html.escape("\n".join(useful).strip())


def build_html(package_dir: Path, title: str) -> str:
    rows = read_case_rows(package_dir)
    rows.sort(key=lambda r: (r["age"], r["case_type"], int(r["act"])))
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["age"], []).append(row)

    parts = [
        "<!doctype html>",
        "<html lang='es'>",
        "<head>",
        "<meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title>",
        "<style>",
        "body{font-family:Georgia,serif;margin:0;background:#f3efe6;color:#1b1b1b;line-height:1.45;}",
        "header{padding:36px 48px;background:linear-gradient(135deg,#f2e8c9,#d8e7f2);border-bottom:1px solid #c9c0ae;}",
        "main{padding:28px 40px 80px;max-width:1600px;margin:0 auto;}",
        "h1,h2,h3{margin:0 0 12px;}",
        "p.lead{max-width:980px;font-size:18px;}",
        ".global{display:grid;grid-template-columns:1.1fr 1fr;gap:24px;align-items:start;margin:26px 0 34px;}",
        ".global img{width:100%;border-radius:14px;box-shadow:0 10px 28px rgba(0,0,0,.10);}",
        ".age-section{margin-top:44px;padding-top:18px;border-top:2px solid #d4ccb9;}",
        ".overview{margin:14px 0 20px;}",
        ".overview img{max-width:900px;width:100%;border-radius:14px;box-shadow:0 10px 28px rgba(0,0,0,.10);}",
        ".card{background:#fffdf8;border:1px solid #ddd2bc;border-radius:18px;padding:20px;margin:22px 0;box-shadow:0 10px 24px rgba(0,0,0,.06);}",
        ".meta{display:flex;flex-wrap:wrap;gap:14px 20px;margin:10px 0 18px;font-size:15px;}",
        ".tag{display:inline-block;padding:6px 10px;border-radius:999px;background:#ece3cf;border:1px solid #ccb98a;}",
        ".two{display:grid;grid-template-columns:1fr 1fr;gap:18px;}",
        ".three{display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px;}",
        "video,img{width:100%;border-radius:14px;background:#000;}",
        "pre{white-space:pre-wrap;background:#f7f3ea;border:1px solid #ddd2bc;border-radius:12px;padding:14px;}",
        ".small{font-size:14px;color:#4f4a40;}",
        "@media (max-width:1100px){.global,.two,.three{grid-template-columns:1fr;}}",
        "</style>",
        "</head>",
        "<body>",
        "<header>",
        f"<h1>{html.escape(title)}</h1>",
        "<p class='lead'>Narrativa completa para mostrar a clinicos y a jurado tecnico: video de pose, articulaciones identificadas, senales biomecanicas, referencia de alta calidad, comparacion temporal y resultado concreto.</p>",
        "</header>",
        "<main>",
        "<section class='global'>",
        "<div>",
        "<h2>Ruta de lectura sugerida</h2>",
        "<p>1. Observe la figura de palitos. 2. Verifique los keypoints. 3. Revise las senales principales. 4. Compare con el medoid de alta calidad. 5. Ubique el caso dentro de la distribucion de su accion. 6. Cierre con la frase resumen del caso.</p>",
        "<p class='small'>Los casos fueron seleccionados automaticamente desde el split de validacion. En el paquete clinico se usan casos cercano / tipico / distante. En la version tecnica puede usarse un caso representativo por accion.</p>",
        "</div>",
        f"<div><img src='{html.escape(rel_path(package_dir, package_dir / 'angle_feature_dictionary.png'))}' alt='Diccionario de angulos'></div>",
        "</section>",
    ]

    for age, age_rows in grouped.items():
        parts.append(f"<section class='age-section'><h2>Grupo Etario {html.escape(age)}</h2>")
        overview = package_dir / f"age_{age}" / f"age_{age}_selection_overview.png"
        if overview.exists():
            parts.append(f"<div class='overview'><img src='{html.escape(rel_path(package_dir, overview))}' alt='Seleccion grupo {html.escape(age)}'></div>")
        for row in age_rows:
            case_dir = package_dir / Path(row["case_dir"]).relative_to(package_dir)
            summary = load_summary(case_dir)
            parts.append("<article class='card'>")
            parts.append(f"<h3>{html.escape(row['sample_id'])}</h3>")
            parts.append(
                "<div class='meta'>"
                f"<span class='tag'>tipo: {html.escape(row['case_type'])}</span>"
                f"<span class='tag'>accion: {html.escape(row['act'])}</span>"
                f"<span class='tag'>label: {html.escape(row['label_index'])} ({html.escape(row['label_name'])})</span>"
                f"<span class='tag'>distancia: {html.escape(row['distance_mean'])}</span>"
                f"<span class='tag'>percentil: {html.escape(row['distance_percentile'])}</span>"
                f"<span class='tag'>angulo foco: {html.escape(row.get('focus_angle', ''))}</span>"
                "</div>"
            )
            if summary:
                parts.append(f"<pre>{summary}</pre>")
            parts.append("<div class='three'>")
            for name in ["sample_pose.mp4", "reference_pose.mp4", "focus_feature_comparison.mp4"]:
                path = case_dir / name
                if path.exists():
                    parts.append(
                        f"<div><video controls preload='metadata' src='{html.escape(rel_path(package_dir, path))}'></video><p class='small'>{html.escape(name)}</p></div>"
                    )
            parts.append("</div>")
            parts.append("<div class='two'>")
            for name in ["signal_comparison.png", "phase_comparison.png", "dtw_alignment.png", "distance_distribution.png"]:
                path = case_dir / name
                if path.exists():
                    parts.append(
                        f"<div><img src='{html.escape(rel_path(package_dir, path))}' alt='{html.escape(name)}'><p class='small'>{html.escape(name)}</p></div>"
                    )
            parts.append("</div>")
            parts.append("</article>")
        parts.append("</section>")

    parts.extend(["</main>", "</body>", "</html>"])
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    package_dir = Path(args.package_dir)
    out_path = package_dir / "presentation.html"
    out_path.write_text(build_html(package_dir, args.title), encoding="utf-8")
    print(f"HTML presentation written to: {out_path}")


if __name__ == "__main__":
    main()
