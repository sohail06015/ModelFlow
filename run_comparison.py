import base64
from pathlib import Path
import subprocess
import sys
import webbrowser

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


project_dir = Path(__file__).resolve().parent

workflows = [
    ("withoutpipeline.py", "TRADITIONAL WORKFLOW"),
    ("pipeline.py", "PIPELINE WORKFLOW")
]

for script, name in workflows:
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}", flush=True)
    subprocess.run(
        [sys.executable, str(project_dir / script)],
        cwd=project_dir,
        check=True
    )

traditional_results = pd.read_csv(
    project_dir / "traditional_model_comparison.csv"
).set_index("Model")
pipeline_results = pd.read_csv(
    project_dir / "model_comparison.csv"
).set_index("Model")

shared_models = traditional_results.index.intersection(
    pipeline_results.index,
    sort=False
)
if shared_models.empty:
    raise ValueError("No matching models were found to compare.")

metrics = ["Test Accuracy", "CV Accuracy"]
figure, axes = plt.subplots(1, len(metrics), figsize=(13, 5), sharey=True)
positions = range(len(shared_models))
bar_width = 0.36

for axis, metric in zip(axes, metrics):
    axis.bar(
        [position - bar_width / 2 for position in positions],
        traditional_results.loc[shared_models, metric],
        bar_width,
        label="Without Pipeline"
    )
    axis.bar(
        [position + bar_width / 2 for position in positions],
        pipeline_results.loc[shared_models, metric],
        bar_width,
        label="With Pipeline"
    )
    axis.set_title(metric)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(shared_models, rotation=20, ha="right")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", linestyle="--", alpha=0.4)

axes[0].set_ylabel("Score")
axes[-1].legend()
figure.suptitle("Traditional vs Pipeline Workflow Comparison")
figure.tight_layout()
chart_path = project_dir / "workflow_comparison.png"
figure.savefig(chart_path, bbox_inches="tight")
plt.close(figure)

print(f"\nWorkflow comparison graph saved to {chart_path.name}")
print(
    "The graph compares test and cross-validation accuracy "
    "for the models shared by both workflows."
)

charts = [
    ("Workflow Comparison", chart_path),
    ("Model KPI Comparison", project_dir / "model_kpi_comparison.png"),
    ("Pipeline ROC Curve", project_dir / "roc_curve.png")
]
chart_sections = []
for title, image_path in charts:
    encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
    chart_sections.append(
        f'<section><h2>{title}</h2>'
        f'<img src="data:image/png;base64,{encoded_image}" '
        f'alt="{title}"></section>'
    )

report_path = project_dir / "workflow_report.html"
report_path.write_text(
    "<!doctype html><html><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
    "<title>Model Workflow Graphs</title>"
    "<style>body{font-family:Arial,sans-serif;margin:2rem;background:#f4f6f8}"
    "section{background:white;padding:1rem;margin:1rem auto;max-width:1100px}"
    "img{width:100%;height:auto}</style></head><body>"
    "<h1>Model Workflow Graphs</h1>"
    + "".join(chart_sections)
    + "</body></html>",
    encoding="utf-8"
)

if not webbrowser.open_new_tab(report_path.as_uri()):
    raise RuntimeError(
        f"Could not open the graph report automatically: {report_path}"
    )
print("All graphs opened in your browser.")
