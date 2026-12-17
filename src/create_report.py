
from pathlib import Path
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
CHART_PATH = ROOT / "scorer_results" / "candidate_december.png"
OUTPUT_PATH = REPORT_DIR / "Spotter_ML_Assessment_Report.pdf"

REPORT_DIR.mkdir(exist_ok=True)

if not CHART_PATH.exists():
    raise FileNotFoundError(
        f"December chart not found: {CHART_PATH}"
    )


# --------------------------------------------------
# 2. DOCUMENT SETTINGS
# --------------------------------------------------

doc = SimpleDocTemplate(
    str(OUTPUT_PATH),
    pagesize=A4,
    rightMargin=48,
    leftMargin=48,
    topMargin=55,
    bottomMargin=50,
)

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=15,
    )
)

styles.add(
    ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        leading=17,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#526579"),
        spaceAfter=12,
    )
)

styles.add(
    ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=19,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=15,
        spaceAfter=8,
    )
)

styles.add(
    ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=15,
        spaceAfter=7,
    )
)

styles.add(
    ParagraphStyle(
        name="SmallNote",
        parent=styles["BodyText"],
        fontSize=8,
        leading=12,
        textColor=colors.HexColor("#555555"),
        spaceAfter=6,
    )
)


# --------------------------------------------------
# 3. HEADER AND FOOTER
# --------------------------------------------------

def add_page_number(canvas, document):
    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(
        colors.HexColor("#D5DDE7")
    )

    canvas.line(
        48,
        height - 38,
        width - 48,
        height - 38,
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(
        colors.HexColor("#667085")
    )

    canvas.drawString(
        48,
        height - 30,
        "SPOTTER | FREIGHT RATE PREDICTION",
    )

    canvas.drawRightString(
        width - 48,
        28,
        f"Page {document.page}",
    )

    canvas.restoreState()


# --------------------------------------------------
# 4. TABLE HELPER
# --------------------------------------------------

def make_table(data, widths):
    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#17365D"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (-1, 0),
                    "Helvetica-Bold",
                ),
                (
                    "FONTNAME",
                    (0, 1),
                    (-1, -1),
                    "Helvetica",
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
                (
                    "LEADING",
                    (0, 0),
                    (-1, -1),
                    11,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor("#D5DDE7"),
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE",
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F2F5F9"),
                    ],
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
            ]
        )
    )

    return table


# --------------------------------------------------
# 5. CONTENT
# --------------------------------------------------

story = []

P = lambda text: Paragraph(
    text,
    styles["BodyCustom"]
)

H = lambda text: Paragraph(
    text,
    styles["SectionHeading"]
)


# --------------------------------------------------
# COVER PAGE
# --------------------------------------------------

story.append(Spacer(1, 75))

story.append(
    Paragraph(
        "MACHINE LEARNING<br/>ENGINEERING ASSESSMENT",
        styles["ReportTitle"],
    )
)

story.append(
    Paragraph(
        "Freight Rate Prediction",
        styles["Subtitle"],
    )
)

story.append(Spacer(1, 25))

cover_data = [
    ["Project", "Freight Rate Prediction"],
    ["Assessment", "Machine Learning Engineer"],
    ["Candidate", "Harshitha Selvaraj"],
    ["Model", "HistGradientBoostingRegressor"],
    ["Training Dataset", "48,000 records"],
    ["Prediction Dataset", "12,000 validation records"],
    ["December Forecast", "31 daily predictions"],
    ["Report Date", date.today().strftime("%d %B %Y")],
]

cover_table = Table(
    cover_data,
    colWidths=[1.8 * inch, 4.1 * inch],
)

cover_table.setStyle(
    TableStyle(
        [
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#E8EEF6"),
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (0, -1),
                colors.HexColor("#17365D"),
            ),
            (
                "FONTNAME",
                (0, 0),
                (0, -1),
                "Helvetica-Bold",
            ),
            (
                "FONTNAME",
                (1, 0),
                (1, -1),
                "Helvetica",
            ),
            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                9,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#D5DDE7"),
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                9,
            ),
        ]
    )
)

story.append(cover_table)
story.append(Spacer(1, 35))

story.append(
    Paragraph(
        "This report documents the data preparation, "
        "feature engineering, chronological validation, "
        "model selection, final prediction generation, "
        "and December 2025 freight-rate forecasting process.",
        styles["Subtitle"],
    )
)

story.append(PageBreak())


# --------------------------------------------------
# 1. PROJECT OVERVIEW
# --------------------------------------------------

story.append(H("1. Project Overview"))

story.append(
    P(
        "The objective of this assessment is to develop a "
        "machine learning regression model that predicts "
        "freight load rates using historical shipment "
        "information. The model uses shipment distance, "
        "pickup and delivery locations, equipment type, "
        "weight, date-related information, and available "
        "market signals."
    )
)

story.append(
    P(
        "The completed solution trains a final model on "
        "all 48,000 labeled development records, generates "
        "predictions for 12,000 validation records, and "
        "produces daily predictions for the 31 days of "
        "December 2025."
    )
)


# --------------------------------------------------
# 2. DATASET DESCRIPTION
# --------------------------------------------------

story.append(H("2. Dataset Description"))

dataset_data = [
    ["Dataset", "Records", "Purpose"],
    ["train-test.csv", "48,000", "Model development and training"],
    ["validation.csv", "12,000", "Final prediction generation"],
    ["december-chart-inputs.csv", "31", "December daily forecasting"],
]

story.append(
    make_table(
        dataset_data,
        [1.8 * inch, 1.0 * inch, 3.1 * inch],
    )
)

story.append(Spacer(1, 10))

story.append(
    P(
        "The training data contains the target variable "
        "<b>posted_rate</b>. The validation dataset does not "
        "contain this target. The December input dataset "
        "contains the required route, distance, equipment, "
        "weight, and date information."
    )
)

story.append(
    P(
        "Missing values were identified in weight and "
        "market_index during development data inspection. "
        "The December input dataset does not provide all "
        "features available in the training data."
    )
)


# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

story.append(H("3. Data Preprocessing"))

story.append(
    P(
        "Numerical features were processed using median "
        "imputation. Missing-value indicators were added "
        "to help the model identify incomplete observations."
    )
)

story.append(
    P(
        "Categorical features included pickup, delivery, "
        "and equipment. Missing categorical values were "
        "handled using most-frequent-value imputation, "
        "followed by one-hot encoding. Unknown categories "
        "were handled using the ignore-unknown setting."
    )
)

story.append(
    P(
        "Identifiers and the target variable were excluded "
        "from model inputs. In particular, load_id, date "
        "after date-feature extraction, posted_rate, and "
        "predicted_rate were not used as model features."
    )
)


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

story.append(H("4. Feature Engineering"))

feature_data = [
    ["Feature", "Description"],
    ["month", "Month extracted from shipment date"],
    ["day_of_year", "Day number within the year"],
    ["day_of_week", "Weekday extracted from date"],
    ["month_sin / month_cos", "Cyclic representation of month"],
    ["weight_abs", "Absolute shipment weight"],
    ["weight_negative", "Indicator for negative weight"],
    ["weight_missing", "Indicator for missing weight"],
    ["market_missing", "Indicator for missing market index"],
    ["quote_missing", "Indicator for missing quote signal"],
    ["lat_diff / lon_diff", "Pickup-to-delivery coordinate differences"],
    ["geo_distance", "Haversine distance between available coordinates"],
]

story.append(
    make_table(
        feature_data,
        [1.7 * inch, 4.2 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "Date information was transformed into numerical "
        "and cyclic features. Geographic differences and "
        "Haversine distance were engineered where "
        "coordinates were available."
    )
)


# --------------------------------------------------
# 5. VALIDATION STRATEGY
# --------------------------------------------------

story.append(H("5. Chronological Validation Strategy"))

story.append(
    P(
        "A chronological validation strategy was used "
        "instead of a random split. This better represents "
        "the practical forecasting situation, where a model "
        "is trained on earlier shipments and evaluated on "
        "later shipments."
    )
)

fold_data = [
    ["Fold", "Training Period", "Evaluation Period"],
    ["Fold 1", "January–June 2025", "July–August 2025"],
    ["Fold 2", "January–August 2025", "September–October 2025"],
]

story.append(
    make_table(
        fold_data,
        [1.0 * inch, 2.4 * inch, 2.5 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "The reported metrics are based on these "
        "development-period experiments. They are not "
        "the final hidden validation metrics. The official "
        "assessment scorer confirmed the structure and "
        "completeness of the submitted prediction files; "
        "Spotter calculates final validation metrics "
        "after submission."
    )
)


# --------------------------------------------------
# 6. MODEL COMPARISON
# --------------------------------------------------

story.append(H("6. Model Comparison"))

comparison_data = [
    ["Model", "Average RMSE", "Average MAE", "Average R²"],
    ["Tuned HistGradientBoosting", "$630.72", "$124.46", "0.8251"],
    ["Extra Trees", "$686.24", "$174.20", "0.7929"],
    ["Random Forest", "$707.79", "$223.23", "0.7780"],
]

story.append(
    make_table(
        comparison_data,
        [2.3 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "The tuned HistGradientBoosting model achieved "
        "the best average chronological validation "
        "performance among the compared configurations."
    )
)

story.append(
    P(
        "The reported comparison uses leakage-free "
        "feature sets. Earlier experiments that included "
        "the target variable in the input features were "
        "excluded from model selection and reporting."
    )
)


# --------------------------------------------------
# 7. FINAL MODEL
# --------------------------------------------------

story.append(H("7. Final Model Configuration"))

model_data = [
    ["Parameter", "Selected Value"],
    ["Estimator", "HistGradientBoostingRegressor"],
    ["Loss", "absolute_error"],
    ["max_leaf_nodes", "15"],
    ["learning_rate", "0.05"],
    ["max_iter", "300"],
    ["l2_regularization", "1.0"],
    ["random_state", "42"],
    ["Training records", "48,000"],
    ["Target variable", "posted_rate"],
]

story.append(
    make_table(
        model_data,
        [2.1 * inch, 3.8 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "After selecting the model configuration through "
        "chronological validation, the final pipeline was "
        "fitted on the complete labeled training dataset."
    )
)

story.append(
    P(
        "The trained pipeline was saved as "
        "<b>final_model.joblib</b> for reproducibility."
    )
)


# --------------------------------------------------
# 8. PREDICTION OUTPUTS
# --------------------------------------------------

story.append(H("8. Prediction Generation"))

prediction_data = [
    ["Output", "Records", "Status"],
    ["validation_predictions.csv", "12,000", "Generated"],
    ["December chart input file", "31", "Generated"],
    ["candidate_december.png", "1 chart", "Generated"],
    ["final_model.joblib", "1 model", "Saved"],
]

story.append(
    make_table(
        prediction_data,
        [2.6 * inch, 1.2 * inch, 2.1 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "All validation predictions were checked for "
        "missing values and positivity. The output "
        "contains the required load_id and predicted_rate "
        "columns."
    )
)

story.append(
    P(
        "The December file contains the required seven "
        "columns in the specified order and one prediction "
        "for each date from December 1 to December 31, 2025."
    )
)


# --------------------------------------------------
# 9. DECEMBER CHART
# --------------------------------------------------

story.append(PageBreak())

story.append(H("9. December 2025 Freight Rate Predictions"))

story.append(
    P(
        "The following chart was generated by the official "
        "assessment scorer using the December prediction "
        "file."
    )
)

reader = ImageReader(str(CHART_PATH))
image_width, image_height = reader.getSize()

max_width = 6.8 * inch
max_height = 5.5 * inch

scale = min(
    max_width / image_width,
    max_height / image_height,
)

chart = Image(
    str(CHART_PATH),
    width=image_width * scale,
    height=image_height * scale,
)

story.append(
    KeepTogether(
        [
            chart,
            Spacer(1, 10),
            P(
                "The generated December predictions ranged "
                "from approximately $1,126.62 to $1,126.73."
            ),
        ]
    )
)

story.append(
    P(
        "The December inputs do not contain market_index, "
        "quote_signal, or geographic coordinates. These "
        "features are therefore unavailable for those "
        "predictions and are handled by the fitted "
        "preprocessing pipeline. The near-constant "
        "predictions should be interpreted with this "
        "input limitation in mind."
    )
)


# --------------------------------------------------
# 10. OFFICIAL SCORER VERIFICATION
# --------------------------------------------------

story.append(H("10. Official Scorer Verification"))

verification_data = [
    ["Validation", "Result"],
    ["Validation prediction rows", "12,000 validated"],
    ["December prediction rows", "31 validated"],
    ["Prediction format", "Passed"],
    ["December dates and columns", "Passed"],
    ["December chart generation", "Successful"],
]

story.append(
    make_table(
        verification_data,
        [2.7 * inch, 3.2 * inch],
    )
)

story.append(Spacer(1, 8))

story.append(
    P(
        "The official scorer completed successfully and "
        "reported: 'Validated 12,000 final predictions' "
        "and 'Validated 31 fixed December predictions'. "
        "The scorer generated "
        "<b>scorer_results/candidate_december.png</b>."
    )
)


# --------------------------------------------------
# 11. CONCLUSION
# --------------------------------------------------

story.append(H("11. Conclusion"))

story.append(
    P(
        "A complete freight-rate prediction pipeline was "
        "developed using Python and scikit-learn. The "
        "solution includes preprocessing, feature "
        "engineering, chronological model evaluation, "
        "final model training, and prediction generation."
    )
)

story.append(
    P(
        "The tuned HistGradientBoosting configuration "
        "achieved the best average performance among "
        "the evaluated models. The final prediction files "
        "passed the official structural validation checks."
    )
)

story.append(
    P(
        "The final hidden validation performance remains "
        "to be determined by Spotter after submission."
    )
)


# --------------------------------------------------
# 12. BUILD PDF
# --------------------------------------------------

doc.build(
    story,
    onFirstPage=add_page_number,
    onLaterPages=add_page_number,
)

print("\n====================================")
print("TECHNICAL REPORT CREATED")
print("====================================")
print(f"Report: {OUTPUT_PATH}")
print(f"Chart included: {CHART_PATH.exists()}")
print("====================================")
