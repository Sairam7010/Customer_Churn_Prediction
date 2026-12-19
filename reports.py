from io import BytesIO
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4


def summary(df, source):
    buf = BytesIO()
    pdf = Canvas(buf, pagesize=A4)
    pdf.setTitle("Churn Studio | Prediction summary")

    def line(x, y, text, size=11, color="#193457", bold=False):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        pdf.drawString(x, y, str(text))

    pdf.setFillColor("#102341")
    pdf.rect(0, 690, 600, 155, fill=1, stroke=0)
    line(44, 794, "CHURN STUDIO    /    " + source.upper(), 11, "#99c1ff", True)
    line(44, 736, "Prediction summary", 28, "#ffffff", True)
    dates = df.created_at.dropna()
    line(
        44,
        658,
        (
            f"Filtered records from {dates.min().date()} to {dates.max().date()}"
            if len(dates)
            else "Dates unavailable"
        ),
    )
    for x, title, value in [
        (44, "Predictions", len(df)),
        (220, "Predicted churn", int(df.prediction.eq("Churn").sum())),
        (398, "Flagged share", f"{df.prediction.eq('Churn').mean():.1%}"),
    ]:
        line(x, 605, title)
        line(x, 568, value, 23, "#265ce2", True)
    line(44, 500, "Contract breakdown", 17, bold=True)
    for x, t in zip(
        [44, 230, 325, 430], ["Contract", "Records", "Flagged", "Mean risk"]
    ):
        line(x, 453, t, 11, bold=True)
    for i, (key, g) in enumerate(df.groupby("contract", dropna=False)):
        if i >= 9:
            break
        for x, v in zip(
            [44, 230, 325, 430],
            [
                str(key)[:28],
                len(g),
                g.prediction.eq("Churn").sum(),
                f"{g.churn_probability.mean():.1f}%",
            ],
        ):
            line(x, 420 - i * 28, v)
    line(44, 132, "Interpretation", 13, bold=True)
    line(44, 107, "Each row is a prediction. One customer may appear more than once.")
    line(
        44,
        88,
        "These records do not establish actual cancellations or retention outcomes.",
    )
    pdf.save()
    return buf.getvalue()
