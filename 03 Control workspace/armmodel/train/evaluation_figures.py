"""Render publication figures and tables from the saved run reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


# 178 mm is a common two-column figure width. Text remains editable in PDF.
WIDTH = 178 / 25.4
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "axes.linewidth": .65,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "pdf.fonttype": 42, "savefig.facecolor": "white",
}
METRICS = (
    ("position_mm", "Position", "mm"),
    ("linear_velocity_m_s", "Linear velocity", "m s$^{-1}$"),
    ("linear_acceleration_m_s2", "Linear acceleration", "m s$^{-2}$"),
    ("rotation_vector_rad", "Rotation vector", "rad"),
    ("angular_velocity_rad_s", "Angular velocity", "rad s$^{-1}$"),
    ("angular_acceleration_rad_s2", "Angular acceleration", "rad s$^{-2}$"),
)
SPLIT_STYLES = {"validation": ("#0072B2", "o"), "test": ("#B94E00", "s")}
LINE_STYLES = {("validation",False):"-", ("validation",True):":", ("test",False):"--", ("test",True):"-."}
TABLE_HEADERS = ("Position\n(mm)", "Linear velocity\n(m s$^{-1}$)", "Linear accel.\n(m s$^{-2}$)",
                 "Rotation vector\n(rad)", "Angular velocity\n(rad s$^{-1}$)", "Angular accel.\n(rad s$^{-2}$)")


def _load_reports(directory, sample_limit):
    suffix = f"_sample_{sample_limit}" if sample_limit is not None else ""
    reports = []
    for split in SPLIT_STYLES:
        group = {}
        for checkpoint in ("best", "last"):
            path = directory/f"{checkpoint}_{split}{suffix}.json"
            if not path.is_file():
                continue
            report = json.loads(path.read_text(encoding="utf8"))
            identity = (report["inference_signature"],report["dataset_index_sha256"],report["windows"])
            if identity not in group:
                group[identity] = dict(report,labels=[])
            group[identity]["labels"].append(checkpoint)
        reports.extend(group.values())
    if not reports:
        raise ValueError(f"No matching report JSON files in {directory}")
    return reports


def _axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E0E0E0",linewidth=.45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def _panel(ax, letter, title):
    ax.set_title(title,loc="left",pad=6)
    ax.text(-.12,1.055,letter,transform=ax.transAxes,weight="bold",fontsize=10,
            ha="left",va="bottom")


def _save(fig, output, name):
    pdf, png = output/f"{name}.pdf",output/f"{name}.png"
    FigureCanvasAgg(fig)
    fig.savefig(pdf,metadata={"Title":name.replace("_"," ").title()})
    fig.savefig(png,dpi=600)
    return [pdf,png]


def _training(history, output):
    fig = Figure(figsize=(WIDTH,2.55))
    loss,position = fig.subplots(1,2)
    fig.subplots_adjust(left=.097,right=.98,bottom=.23,top=.83,wspace=.44)
    epochs = [row["epoch"] for row in history]
    for key,color,marker,style in (("train","#222222","o","-"),("validation","#0072B2","s","--")):
        loss.plot(epochs,[row[key]["loss"] for row in history],label={"train":"Training","validation":"Validation"}[key],
                  color=color,marker=marker,linestyle=style,markersize=3,linewidth=1.)
    loss.legend(loc="upper right",ncol=1)
    loss.set_ylabel("Normalized Smooth L1 loss")
    _panel(loss,"a","Optimization")

    series = [(row["epoch"],row["validation"].get("by_horizon",{}).get("position_mm")) for row in history]
    series = [(epoch,values) for epoch,values in series if values]
    if series:
        for index,label,color,marker,style in ((0,"5 ms","#0072B2","o","-"),(2,"15 ms","#007A59","^","--"),
                                                (4,"25 ms","#B94E00","s",":")):
            position.plot([epoch for epoch,_ in series],[values[index] for _,values in series],label=label,
                          color=color,linestyle=style,marker=marker,markersize=3,linewidth=1.)
        position.legend(loc="upper right")
    else:
        position.text(.5,.5,"Position metrics unavailable",transform=position.transAxes,ha="center",va="center")
    position.set_ylabel("Mean position error (mm)")
    _panel(position,"b","Validation accuracy")
    for axis in (loss,position):
        _axes_style(axis)
        axis.set_xlabel("Epoch")
        if len(epochs) == 1:
            axis.set_xlim(epochs[0]-.5,epochs[0]+.5)
            axis.set_xticks(epochs)
        else:
            axis.set_xlim(epochs[0]-.25,epochs[-1]+.4)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True,prune="both"))
    return _save(fig,output,"training_history")


def _forecast(reports, output):
    horizons = reports[0]["horizons_ms"]
    if any(r["horizons_ms"]!=horizons for r in reports):
        raise ValueError("The forecast panels require a common set of prediction horizons.")
    fig = Figure(figsize=(WIDTH,4.35))
    axes = fig.subplots(2,3,sharex=True)
    fig.subplots_adjust(left=.108,right=.98,bottom=.15,top=.82,wspace=.47,hspace=.60)
    multiple = any(sum(r["split"]==split for r in reports)>1 for split in SPLIT_STYLES)
    for index,(axis,(key,title,unit)) in enumerate(zip(axes.flat,METRICS)):
        for report in reports:
            color,marker = SPLIT_STYLES[report["split"]]
            last_only = report["labels"] == ["last"]
            label = report["split"].title()
            if multiple:
                label += ", " + "/".join(report["labels"])
            axis.plot(horizons,report["by_horizon"][key],label=label,
                      color=color,linestyle=LINE_STYLES[report["split"],last_only],marker=marker,markersize=3.5,
                      markerfacecolor="white" if last_only or report["split"]=="test" else color,linewidth=1.)
        _panel(axis,chr(97+index),title)
        _axes_style(axis)
        axis.set_ylabel(f"Mean error ({unit})")
        axis.set_ylim(bottom=0.)
        axis.set_xticks(horizons)
    for axis in axes[-1]:
        axis.set_xlabel("Forecast horizon (ms)")
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.99),ncol=len(labels),columnspacing=1.5)
    return _save(fig,output,"forecast_error")


def _table(reports, output):
    horizon = reports[0]["horizons_ms"][-1]
    fig = Figure(figsize=(WIDTH,1.20+.23*len(reports)))
    ax = fig.subplots()
    fig.subplots_adjust(left=.013,right=.987,top=.85,bottom=.11)
    ax.set_axis_off()
    centers = [.058,.167,.264,.353,.470,.587,.703,.820,.939]
    headers = ("Split","Checkpoint","Windows",*TABLE_HEADERS)
    ax.set_xlim(0,1)
    ax.set_ylim(-.1,len(reports)+2.)
    ax.hlines([len(reports)+1.3,.05],.002,.998,color="#222222",linewidth=.85)
    ax.hlines(len(reports)+.37,.002,.998,color="#555555",linewidth=.55)
    for center,header in zip(centers,headers):
        ax.text(center,len(reports)+.84,header,ha="center",va="center",fontsize=7.4)
    for index,report in enumerate(reports):
        values = [report["split"].title()," / ".join(report["labels"]),f'{report["windows"]:,}',
                  *(f'{report["by_horizon"][key][-1]:.4g}' for key,_,_ in METRICS)]
        for center,value in zip(centers,values):
            ax.text(center,len(reports)-index-.44,value,ha="center",va="center",fontsize=8)
    ax.set_title(f"Forecast errors at {horizon} ms",loc="left",fontsize=9,pad=4)
    return _save(fig,output,"forecast_summary_table")


def _source_data(reports, output):
    path = output/"forecast_source_data.csv"
    with path.open("w",encoding="utf8",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split","checkpoint","windows","horizon_ms",*(key for key,_,_ in METRICS)])
        for report in reports:
            for index,horizon in enumerate(report["horizons_ms"]):
                writer.writerow([report["split"],"/".join(report["labels"]),report["windows"],horizon,
                                 *(report["by_horizon"][key][index] for key,_,_ in METRICS)])
    return path


def render_run(run, *, sample_limit=None):
    run = Path(run)
    directory = run/"evaluation"
    reports = _load_reports(directory,sample_limit)
    output = directory if sample_limit is None else directory/f"sample_{sample_limit}"
    output.mkdir(exist_ok=True)
    history_path = run/"metrics.json"
    history = json.loads(history_path.read_text(encoding="utf8")) if history_path.is_file() else []
    with matplotlib.rc_context(STYLE):
        files = _training(history,output) if history else []
        files.extend(_forecast(reports,output))
        files.extend(_table(reports,output))
    files.append(_source_data(reports,output))
    caption = output/"captions.md"
    scope = "Full evaluation splits" if sample_limit is None else "Evenly spaced evaluation subsamples"
    sample_sizes = ", ".join(
        f'{r["split"]} ({"/".join(r["labels"])}): {r["windows"]:,} windows' for r in reports)
    merged = (" Checkpoints with identical inference signatures within a split are shown as a single series."
              if any(len(r["labels"])>1 for r in reports) else "")
    caption.write_text(
        "# Figure and table captions\n\n"
        "**Figure 1 | Training history.** (a) Normalized Smooth L1 loss for training and validation. "
        "(b) Mean validation position error at 5, 15 and 25 ms, recorded during training.\n\n"
        "**Figure 2 | Multi-horizon forecast accuracy.** Curves show mean Euclidean errors at five forecast horizons. "
        "Rotation error is the norm of the difference between rotation vectors. "
        f"{scope}: {sample_sizes}.{merged}\n\n"
        f"**Table 1 | Forecast errors at {reports[0]['horizons_ms'][-1]} ms.** "
        "Values are means across evaluation windows. The table reports the window count for each series. "
        "Full-precision values for every horizon are provided in forecast_source_data.csv.\n",
        encoding="utf8",
    )
    files.append(caption)
    return files
