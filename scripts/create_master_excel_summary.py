from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def build_master_excel_summary():
    output_path = Path("FYP_Master_Results_Summary.xlsx")
    wb = openpyxl.Workbook()

    # Define Styles
    header_fill = PatternFill(
        start_color="1F4E78", end_color="1F4E78", fill_type="solid"
    )
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")

    sub_header_fill = PatternFill(
        start_color="D9E1F2", end_color="D9E1F2", fill_type="solid"
    )
    sub_header_font = Font(name="Calibri", size=11, bold=True, color="000000")

    bold_font = Font(name="Calibri", size=11, bold=True)
    regular_font = Font(name="Calibri", size=11)

    thin_border = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )

    # -------------------------------------------------------------------------
    # TAB 1: Executive Summary & Comparison
    # -------------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Executive Summary"

    ws1.append(["FYP Multimodal Emotion Recognition - Overall Performance"])
    ws1.append([])

    ws1.append(
        [
            "Model Architecture",
            "Test Accuracy (WA)",
            "Unweighted Accuracy (UA)",
            "Weighted F1-Score",
            "Test Loss",
            "Best Val WF1",
            "Best Epoch",
        ]
    )

    summary_data = [
        ["Audio AlexNet (Baseline)", 0.789473, 0.676699, 0.782534, 0.897198, 0.754406, 11],
        ["Text RoBERTa-BiLSTM (Baseline)", 0.854489, 0.868442, 0.858092, 0.510957, 0.816340, 8],
        ["Audio + Text Fusion (Ours)", 0.888545, 0.804021, 0.885349, 0.520745, 0.834950, 7],
    ]

    for row in summary_data:
        ws1.append(row)

    # -------------------------------------------------------------------------
    # TAB 2: Per-Class Performance
    # -------------------------------------------------------------------------
    ws2 = wb.create_sheet(title="Per-Class Performance")

    ws2.append(["Class-Level Precision, Recall, and F1-Scores"])
    ws2.append([])

    ws2.append(
        [
            "Emotion Class",
            "Audio Precision",
            "Audio Recall",
            "Audio F1",
            "Text Precision",
            "Text Recall",
            "Text F1",
            "Fusion Precision",
            "Fusion Recall",
            "Fusion F1",
        ]
    )

    per_class_data = [
        ["Angry", 0.7727, 0.4474, 0.5667, 0.8372, 0.9474, 0.8889, 0.7879, 0.6842, 0.7324],
        ["Happy", 0.8174, 0.8785, 0.8468, 0.9385, 0.8551, 0.8949, 0.8846, 0.9673, 0.9241],
        ["Sad", 0.7042, 0.7042, 0.7042, 0.6706, 0.8028, 0.7308, 0.9643, 0.7606, 0.8504],
    ]

    for row in per_class_data:
        ws2.append(row)

    # -------------------------------------------------------------------------
    # TAB 3: Confusion Matrices
    # -------------------------------------------------------------------------
    ws3 = wb.create_sheet(title="Confusion Matrices")

    ws3.append(["Confusion Matrices (Held-out Test Session 2 - N=323)"])
    ws3.append([])

    # Audio CM
    ws3.append(["Audio AlexNet Baseline"])
    ws3.append(["Actual \\ Predicted", "Angry", "Happy", "Sad"])
    ws3.append(["Angry", 17, 21, 0])
    ws3.append(["Happy", 5, 188, 21])
    ws3.append(["Sad", 0, 21, 50])
    ws3.append([])

    # Text CM
    ws3.append(["Text RoBERTa-BiLSTM Baseline"])
    ws3.append(["Actual \\ Predicted", "Angry", "Happy", "Sad"])
    ws3.append(["Angry", 36, 1, 1])
    ws3.append(["Happy", 4, 183, 27])
    ws3.append(["Sad", 3, 11, 57])
    ws3.append([])

    # Fusion CM
    ws3.append(["Audio + Text Fusion Model"])
    ws3.append(["Actual \\ Predicted", "Angry", "Happy", "Sad"])
    ws3.append(["Angry", 26, 12, 0])
    ws3.append(["Happy", 5, 207, 2])
    ws3.append(["Sad", 2, 15, 54])

    # -------------------------------------------------------------------------
    # Formatting, Styling, and Number Formats
    # -------------------------------------------------------------------------
    for ws in [ws1, ws2, ws3]:
        ws.freeze_panes = "A4"

        # Apply Title Styling
        ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")

        for row in ws.iter_rows(min_row=3):
            for cell in row:
                if cell.value is not None:
                    cell.font = regular_font
                    cell.border = thin_border

                    # Header Formatting
                    if cell.row == 3:
                        cell.fill = header_fill
                        cell.font = header_font
                        cell.alignment = Alignment(horizontal="center", vertical="center")

    # Format Tab 1 Numbers
    for row in range(4, 7):
        ws1[f"A{row}"].font = bold_font
        ws1[f"B{row}"].number_format = "0.00%"
        ws1[f"C{row}"].number_format = "0.00%"
        ws1[f"D{row}"].number_format = "0.00%"
        ws1[f"E{row}"].number_format = "0.0000"
        ws1[f"F{row}"].number_format = "0.00%"

    # Format Tab 2 Numbers
    for row in range(4, 7):
        ws2[f"A{row}"].font = bold_font
        for col_idx in range(2, 11):
            col_letter = get_column_letter(col_idx)
            ws2[f"{col_letter}{row}"].number_format = "0.00%"

    # Format Tab 3 Section Headers
    matrix_header_rows = [3, 9, 15]
    for r in matrix_header_rows:
        ws3[f"A{r}"].font = bold_font
        for c in range(1, 5):
            ws3.cell(row=r+1, column=c).fill = sub_header_fill
            ws3.cell(row=r+1, column=c).font = sub_header_font

    # Apply Green Color Scale to Confusion Matrix Diagonals
    green_fill_rule = ColorScaleRule(
        start_type="num", start_value=0, start_color="FFFFFF",
        end_type="num", end_value=214, end_color="C6EFCE"
    )
    ws3.conditional_formatting.add("B5:D7", green_fill_rule)
    ws3.conditional_formatting.add("B11:D13", green_fill_rule)
    ws3.conditional_formatting.add("B17:D19", green_fill_rule)

    # Auto-fit Column Widths across all sheets
    for ws in [ws1, ws2, ws3]:
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

    wb.save(output_path)
    print(f"Master Excel Summary generated successfully at: {output_path.resolve()}")


if __name__ == "__main__":
    build_master_excel_summary()