"""Create a one-page estimate without persisting profile data."""
from io import BytesIO

from matplotlib.figure import Figure


def prediction_pdf(person, value, bundle, baseline, effects):
    page = Figure(figsize=(8.27, 11.69))
    ink, teal = "#17334A", "#087F82"

    def line(y, text, x=.09, size=11, color=ink, weight="normal"):
        page.text(x, y, text, fontsize=size, color=color, weight=weight, parse_math=False)

    line(.935, "MEDICAL INSURANCE    /    ESTIMATE", color=teal, weight="bold")
    line(.865, f"USD {value:,.2f}", size=30, weight="bold")
    radius = bundle["interval_radius"]
    line(.82, f'{bundle["interval_coverage"]:.0%} prediction interval     '
         f'USD {max(0, value-radius):,.0f} to {value+radius:,.0f}', size=14)
    low, high = bundle["bmi_training_range"]
    if not low <= person["bmi"] <= high:
        line(.785, f"BMI falls outside the training range ({low:.2f} to {high:.2f}). "
             "Reliability may be lower.", size=10, color="#A04118")

    line(.73, "CURRENT PROFILE", color=teal, weight="bold")
    names = dict(age="Age", sex="Sex", bmi="BMI", children="Children",
                 smoker="Smoker", region="Region")
    for i, (field, label) in enumerate(names.items()):
        line(.69 - .035*(i//3), f"{label}   {str(person[field]).title()}", .09+.28*(i%3))
    line(.58, "HOW THE MODEL REACHED THIS ESTIMATE", color=teal, weight="bold")
    line(.54, f"Average prediction across 32 reference profiles     USD {baseline:,.2f}")
    ax = page.add_axes([.25, .245, .55, .26])
    ordered = effects.sort_values()
    bars = ax.barh([names[k] for k in ordered.index], ordered,
                   color=[teal if v >= 0 else "#B34D24" for v in ordered])
    ax.axvline(0, color=ink, lw=.8)
    ax.bar_label(bars, labels=[f"{v:+,.2f}" for v in ordered], padding=5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xticks([])
    ax.margins(x=.36)
    line(.195, "Add the six SHAP contributions in USD to the reference average.", size=10)
    line(.17, "Values are rounded. They explain the prediction and do not establish causation.", size=10)
    line(.105, "Educational estimate only. This is not an insurance quote.", weight="bold")
    line(.075, "Coverage applies across similar cases. Individual charges can fall outside the interval.", size=10)
    output = BytesIO()
    page.savefig(output, format="pdf", metadata={"Title": "Medical insurance estimate"})
    return output.getvalue()
