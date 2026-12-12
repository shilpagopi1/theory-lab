"""Static figures generated from saved Experiment 003 results."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def render_figures(directory, per_seed, aggregated, comparisons):
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    labels = {row["condition"]: row["condition"].replace("_", " ") for row in aggregated}
    colors = dict(zip(labels, ("#595959", "#0072B2", "#009E73", "#CC79A7",
                               "#D55E00", "#56B4E9", "#E69F00")))

    def save(name, plot, *, width=7.2, height=4.2):
        figure = Figure(figsize=(width, height), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        plot(axis)
        axis.spines[["right", "top"]].set_visible(False)
        figure.savefig(output / f"{name}.pdf")
        figure.savefig(output / f"{name}.png", dpi=200)

    for metric, title in (("accuracy", "Solver accuracy across seeds"),
                          ("thinking_completion_rate", "Thinking completion across seeds")):
        def points(axis):
            for index, name in enumerate(labels):
                values = [row[metric] for row in per_seed
                          if row["condition"] == name and row["complete"]]
                offsets = [(i - (len(values) - 1) / 2) * min(0.1, 0.5 / len(values))
                           for i in range(len(values))]
                axis.scatter([index + offset for offset in offsets], values, color=colors[name], s=28)
            axis.set_xticks(range(len(labels)), labels.values(), rotation=25, ha="right")
            axis.set(title=title, ylabel="Fraction of examples", ylim=(-0.04, 1.04))
            axis.grid(axis="y", alpha=0.2)
        save(metric, points)

    def efficiency(axis):
        for row in aggregated:
            x, y = row["mean_avg_thinking_tokens"], row["mean_accuracy"]
            if x is not None and y is not None:
                name = row["condition"]
                axis.scatter(x, y, color=colors[name], label=labels[name])
        if axis.collections:
            axis.legend(frameon=False, loc="best")
        axis.set(title="Accuracy and observed reasoning tokens", xlabel="Mean thinking tokens",
                 ylabel="Accuracy", ylim=(-0.04, 1.04))
        axis.grid(alpha=0.2)
    save("accuracy_vs_thinking_tokens", efficiency)

    def correctness(axis):
        names = [f"{labels[row['first']]} vs {labels[row['second']]}" for row in comparisons]
        left = [0] * len(names)
        for key, label, color in (
            ("both_correct", "Both correct", "#009E73"), ("first_only_correct", "First only", "#0072B2"),
            ("second_only_correct", "Second only", "#E69F00"), ("neither_correct", "Neither", "#999999"),
        ):
            values = [row[key] / (row["num_seeds"] * row["num_problems"]) for row in comparisons]
            axis.barh(names, values, left=left, color=color, label=label)
            left = [x + y for x, y in zip(left, values)]
        if names:
            axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
        axis.set(xlabel="Fraction of paired outcomes", xlim=(0, 1))
        axis.invert_yaxis()
    save("paired_correctness", correctness, width=8.2)
