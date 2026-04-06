"""
Convert ieee_paper.tex to a formatted Word document.
Parses LaTeX content and generates a well-structured .docx file with:
- Proper headings, paragraphs, tables, and figures
- IEEE-style formatting
"""
import re
import os
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE = r"E:\新建文件夹 (10)"
TEX_FILE = os.path.join(BASE, "数维杯", "ieee_paper.tex")
OUT_DOCX = os.path.join(BASE, "数维杯", "ieee_paper.docx")
RESULTS = os.path.join(BASE, "results_ieee")

# Figure mapping: LaTeX include path -> actual file
FIGURE_MAP = {
    "../results_ieee/Question1/Fig1_Risk_Heatmap.png": os.path.join(RESULTS, "Question1", "Fig1_Risk_Heatmap.png"),
    "../results_ieee/Question1/Fig2_City_Comparison.png": os.path.join(RESULTS, "Question1", "Fig2_City_Comparison.png"),
    "../results_ieee/Question1/Fig3_Radar_Chart.png": os.path.join(RESULTS, "Question1", "Fig3_Radar_Chart.png"),
    "../results_ieee/Question1/Fig4_Spatial_Distribution.png": os.path.join(RESULTS, "Question1", "Fig4_Spatial_Distribution.png"),
    "../results_ieee/Question2/Fig5_Correlation_Heatmap.png": os.path.join(RESULTS, "Question2", "Fig5_Correlation_Heatmap.png"),
    "../results_ieee/Question2/Fig6_Sensitivity.png": os.path.join(RESULTS, "Question2", "Fig6_Sensitivity.png"),
    "../results_ieee/Question2/Fig7_Weight_Comparison.png": os.path.join(RESULTS, "Question2", "Fig7_Weight_Comparison.png"),
    "../results_ieee/Question2/Fig8_Contribution_Pie.png": os.path.join(RESULTS, "Question2", "Fig8_Contribution_Pie.png"),
    "../results_ieee/Question3/Fig9_Pareto_Front.png": os.path.join(RESULTS, "Question3", "Fig9_Pareto_Front.png"),
    "../results_ieee/Question3/Fig10_Scenario_Comparison.png": os.path.join(RESULTS, "Question3", "Fig10_Scenario_Comparison.png"),
    "../results_ieee/Question3/Fig11_Measures_Detail.png": os.path.join(RESULTS, "Question3", "Fig11_Measures_Detail.png"),
    "../results_ieee/Validation/FigV1_Combined_Comparison.png": os.path.join(RESULTS, "Validation", "FigV1_Combined_Comparison.png"),
    "../results_ieee/Validation/FigV2_International_Radar.png": os.path.join(RESULTS, "Validation", "FigV2_International_Radar.png"),
    "../results_ieee/Validation/FigV3_Global_Distribution.png": os.path.join(RESULTS, "Validation", "FigV3_Global_Distribution.png"),
    "../results_ieee/Validation/FigV4_Factor_Comparison.png": os.path.join(RESULTS, "Validation", "FigV4_Factor_Comparison.png"),
    "../results_ieee/Validation/FigV5_Sea_Level_Timeseries.png": os.path.join(RESULTS, "Validation", "FigV5_Sea_Level_Timeseries.png"),
}


def clean_latex(text):
    """Remove/convert common LaTeX commands to plain text."""
    # Remove comments
    text = re.sub(r'(?<!\\)%.*', '', text)
    # Citations -> [ref]
    text = re.sub(r'\\cite\{([^}]+)\}', lambda m: '[' + ', '.join(m.group(1).split(',')) + ']', text)
    # References
    text = re.sub(r'\\ref\{[^}]+\}', 'X', text)
    # textit
    text = re.sub(r'\\textit\{([^}]*)\}', r'\1', text)
    # textbf
    text = re.sub(r'\\textbf\{([^}]*)\}', r'\1', text)
    # texttt
    text = re.sub(r'\\texttt\{([^}]*)\}', r'\1', text)
    # Math mode inline
    text = re.sub(r'\$([^$]+)\$', r'\1', text)
    # Special chars
    text = text.replace('\\%', '%').replace('\\&', '&').replace('\\#', '#')
    text = text.replace('``', '"').replace("''", '"')
    text = text.replace('~', ' ').replace('\\,', ' ')
    text = text.replace('\\times', '×').replace('\\rightarrow', '→')
    text = text.replace('\\leq', '≤').replace('\\geq', '≥')
    text = text.replace('\\infty', '∞').replace('\\pm', '±')
    text = text.replace('\\ldots', '…').replace('\\cdot', '·')
    text = text.replace('\\quad', '  ').replace('\\qquad', '    ')
    text = text.replace('\\noindent', '').replace('\\smallskip', '')
    text = text.replace('\\\\', '\n')
    text = text.replace('---', '—').replace('--', '–')
    # Superscript/subscript markers (simplified)
    text = re.sub(r'\^?\{([^}]*)\}', r'\1', text)
    text = re.sub(r'_\{([^}]*)\}', r'_\1', text)
    text = re.sub(r'\^\{([^}]*)\}', r'^\1', text)
    # Remove remaining commands
    text = re.sub(r'\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^}]*)\}', r'\1', text)
    text = re.sub(r'\\[a-zA-Z]+\*?(?:\[[^\]]*\])?', '', text)
    # Clean up braces
    text = text.replace('{', '').replace('}', '')
    # Clean whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = text.strip()
    return text


def add_formatted_paragraph(doc, text, style='Normal', bold=False, italic=False, font_size=None, alignment=None):
    """Add a paragraph with formatting."""
    p = doc.add_paragraph(style=style)
    if alignment:
        p.alignment = alignment
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if font_size:
        run.font.size = Pt(font_size)
    return p


def parse_table(table_text):
    """Parse a LaTeX tabular into rows of cells."""
    # Find tabular content
    m = re.search(r'\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}', table_text, re.DOTALL)
    if not m:
        return []
    content = m.group(1)
    rows = []
    for line in content.split('\n'):
        line = line.strip()
        if not line or line.startswith('\\toprule') or line.startswith('\\midrule') or line.startswith('\\bottomrule'):
            continue
        if '&' in line:
            line = re.sub(r'\\\\.*', '', line)
            cells = [clean_latex(c.strip()) for c in line.split('&')]
            if any(c for c in cells):
                rows.append(cells)
    return rows


def add_table_to_doc(doc, rows, caption=""):
    """Add a table with caption to the document."""
    if not rows:
        return
    if caption:
        cap_text = clean_latex(caption)
        add_formatted_paragraph(doc, cap_text, bold=True, font_size=10,
                                alignment=WD_ALIGN_PARAGRAPH.CENTER)

    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, row in enumerate(rows):
        for j, cell_text in enumerate(row):
            if j < num_cols:
                cell = table.cell(i, j)
                cell.text = cell_text
                for paragraph in cell.paragraphs:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in paragraph.runs:
                        run.font.size = Pt(8)
                        if i == 0:
                            run.bold = True

    doc.add_paragraph()  # spacing


def add_figure_to_doc(doc, fig_path, caption="", width=5.5):
    """Add a figure with caption."""
    real_path = FIGURE_MAP.get(fig_path)
    if real_path and os.path.exists(real_path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(real_path, width=Inches(width))
    else:
        add_formatted_paragraph(doc, f"[Figure: {fig_path}]",
                                alignment=WD_ALIGN_PARAGRAPH.CENTER, italic=True)
    if caption:
        cap_text = clean_latex(caption)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(cap_text)
        run.font.size = Pt(9)
        run.italic = True
    doc.add_paragraph()


def build_docx():
    with open(TEX_FILE, 'r', encoding='utf-8') as f:
        tex = f.read()

    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    # Default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(10)

    # ---- TITLE ----
    title_m = re.search(r'\\title\{.*?\\bf\s+(.*?)\}', tex, re.DOTALL)
    title_text = clean_latex(title_m.group(1)) if title_m else "IEEE Paper"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title_text)
    run.bold = True
    run.font.size = Pt(16)

    # ---- AUTHORS ----
    author_m = re.search(r'\\author\{(.*?)\}', tex, re.DOTALL)
    if author_m:
        author_text = clean_latex(author_m.group(1))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(author_text)
        run.font.size = Pt(11)
    doc.add_paragraph()

    # ---- ABSTRACT ----
    abs_m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.DOTALL)
    if abs_m:
        add_formatted_paragraph(doc, "Abstract", bold=True, font_size=12,
                                alignment=WD_ALIGN_PARAGRAPH.CENTER)
        abs_text = abs_m.group(1).strip()
        # Split abstract from Index Terms
        parts = abs_text.split('Index Terms')
        main_abs = clean_latex(parts[0])
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(main_abs)
        run.font.size = Pt(10)
        run.italic = True

        if len(parts) > 1:
            idx_text = clean_latex(parts[1])
            p = doc.add_paragraph()
            run = p.add_run("Index Terms—")
            run.bold = True
            run.font.size = Pt(10)
            run2 = p.add_run(idx_text.lstrip('—').lstrip('-').strip())
            run2.font.size = Pt(10)
            run2.italic = True
        doc.add_paragraph()

    # ---- MAIN BODY ----
    # Extract body between \maketitle and \begin{thebibliography}
    body_m = re.search(r'\\end\{abstract\}(.*?)\\begin\{thebibliography\}', tex, re.DOTALL)
    if not body_m:
        print("Could not find body!")
        doc.save(OUT_DOCX)
        return

    body = body_m.group(1)

    # Process sections, subsections, subsubsections
    # Split by sections first
    section_counter = 0
    subsection_counter = 0
    subsubsection_counter = 0

    # Process line by line / block by block
    lines = body.split('\n')
    i = 0
    in_itemize = False
    in_enumerate = False
    enum_counter = 0
    in_equation = False
    equation_lines = []
    in_table = False
    table_lines = []
    table_caption = ""
    in_figure = False
    figure_lines = []

    while i < len(lines):
        line = lines[i].strip()

        # Skip comments and empty
        if not line or line.startswith('%'):
            i += 1
            continue

        # Section
        sec_m = re.match(r'\\section\*?\{(.*?)\}', line)
        if sec_m:
            section_counter += 1
            subsection_counter = 0
            subsubsection_counter = 0
            title = clean_latex(sec_m.group(1))
            heading = f"{section_counter}. {title}"
            p = doc.add_heading(heading, level=1)
            for run in p.runs:
                run.font.size = Pt(14)
                run.font.color.rgb = RGBColor(0, 0, 0)
            i += 1
            continue

        # Subsection
        subsec_m = re.match(r'\\subsection\*?\{(.*?)\}', line)
        if subsec_m:
            subsection_counter += 1
            subsubsection_counter = 0
            title = clean_latex(subsec_m.group(1))
            heading = f"{section_counter}.{subsection_counter} {title}"
            p = doc.add_heading(heading, level=2)
            for run in p.runs:
                run.font.size = Pt(12)
                run.font.color.rgb = RGBColor(0, 0, 0)
            i += 1
            continue

        # Subsubsection
        subsub_m = re.match(r'\\subsubsection\*?\{(.*?)\}', line)
        if subsub_m:
            subsubsection_counter += 1
            title = clean_latex(subsub_m.group(1))
            heading = f"{section_counter}.{subsection_counter}.{subsubsection_counter} {title}"
            p = doc.add_heading(heading, level=3)
            for run in p.runs:
                run.font.size = Pt(11)
                run.font.color.rgb = RGBColor(0, 0, 0)
            i += 1
            continue

        # Label lines - skip
        if line.startswith('\\label{'):
            i += 1
            continue

        # Begin figure
        if '\\begin{figure}' in line:
            in_figure = True
            figure_lines = []
            i += 1
            continue

        if in_figure:
            if '\\end{figure}' in line:
                in_figure = False
                fig_text = '\n'.join(figure_lines)
                # Extract image path
                img_m = re.search(r'\\includegraphics.*?\{(.*?)\}', fig_text)
                cap_m = re.search(r'\\caption\{(.*?)\}', fig_text, re.DOTALL)
                img_path = img_m.group(1) if img_m else ""
                caption = cap_m.group(1) if cap_m else ""
                # Determine width
                w = 5.0
                width_m = re.search(r'width=([0-9.]+)\\linewidth', fig_text)
                if width_m:
                    w = float(width_m.group(1)) * 6.0  # scale
                add_figure_to_doc(doc, img_path, caption, min(w, 6.0))
            else:
                figure_lines.append(line)
            i += 1
            continue

        # Begin table
        if '\\begin{table}' in line:
            in_table = True
            table_lines = []
            table_caption = ""
            i += 1
            continue

        if in_table:
            if '\\end{table}' in line:
                in_table = False
                tbl_text = '\n'.join(table_lines)
                cap_m = re.search(r'\\caption\{(.*?)\}', tbl_text)
                if cap_m:
                    table_caption = cap_m.group(1)
                rows = parse_table(tbl_text)
                add_table_to_doc(doc, rows, table_caption)
            else:
                table_lines.append(line)
            i += 1
            continue

        # Equations
        if '\\begin{equation}' in line or '\\begin{align}' in line:
            in_equation = True
            equation_lines = []
            i += 1
            continue

        if in_equation:
            if '\\end{equation}' in line or '\\end{align}' in line:
                in_equation = False
                eq_text = ' '.join(equation_lines)
                eq_clean = clean_latex(eq_text)
                if eq_clean.strip():
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(eq_clean)
                    run.font.size = Pt(10)
                    run.italic = True
            else:
                equation_lines.append(line)
            i += 1
            continue

        # Itemize / enumerate
        if '\\begin{itemize}' in line:
            in_itemize = True
            i += 1
            continue
        if '\\end{itemize}' in line:
            in_itemize = False
            i += 1
            continue
        if '\\begin{enumerate}' in line:
            in_enumerate = True
            enum_counter = 0
            i += 1
            continue
        if '\\end{enumerate}' in line:
            in_enumerate = False
            i += 1
            continue

        if line.startswith('\\item'):
            item_text = line.replace('\\item', '').strip()
            # Collect continuation lines
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if (not next_line or next_line.startswith('\\item') or
                    next_line.startswith('\\end{') or next_line.startswith('\\begin{') or
                    next_line.startswith('\\section') or next_line.startswith('\\subsection')):
                    break
                item_text += ' ' + next_line
                j += 1
            item_clean = clean_latex(item_text)
            if in_enumerate:
                enum_counter += 1
                p = doc.add_paragraph(f"{enum_counter}. {item_clean}", style='List Number')
            else:
                p = doc.add_paragraph(item_clean, style='List Bullet')
            for run in p.runs:
                run.font.size = Pt(10)
            i = j
            continue

        # Regular paragraph text
        if not any(line.startswith(cmd) for cmd in ['\\begin', '\\end', '\\centering',
                                                      '\\small', '\\label', '\\maketitle',
                                                      '\\date', '\\hypersetup']):
            # Collect paragraph lines
            para_lines = [line]
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if (not next_line or next_line.startswith('\\section') or
                    next_line.startswith('\\subsection') or next_line.startswith('\\subsubsection') or
                    next_line.startswith('\\begin{') or next_line.startswith('\\end{') or
                    next_line.startswith('\\item') or next_line.startswith('%') or
                    next_line.startswith('\\label')):
                    break
                para_lines.append(next_line)
                j += 1

            para_text = ' '.join(para_lines)
            para_clean = clean_latex(para_text)

            if para_clean and len(para_clean) > 2:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

                # Handle bold segments
                parts = re.split(r'(Gap \d+:|Priority measures:|Budget-flexible planning:|Inter-regional coordination:|Key findings:|Key observations)', para_clean)
                for k, part in enumerate(parts):
                    if re.match(r'(Gap \d+:|Priority measures:|Budget-flexible planning:|Inter-regional coordination:|Key findings:|Key observations)', part):
                        run = p.add_run(part)
                        run.bold = True
                        run.font.size = Pt(10)
                    elif part.strip():
                        run = p.add_run(part)
                        run.font.size = Pt(10)

            i = j
            continue

        i += 1

    # ---- REFERENCES ----
    doc.add_page_break()
    p = doc.add_heading("References", level=1)
    for run in p.runs:
        run.font.size = Pt(14)
        run.font.color.rgb = RGBColor(0, 0, 0)

    # Parse bibitems
    bib_m = re.search(r'\\begin\{thebibliography\}.*?\n(.*?)\\end\{thebibliography\}', tex, re.DOTALL)
    if bib_m:
        bib_text = bib_m.group(1)
        entries = re.split(r'\\bibitem\{[^}]+\}', bib_text)
        ref_num = 0
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            ref_num += 1
            ref_text = clean_latex(entry)
            if ref_text:
                p = doc.add_paragraph()
                run = p.add_run(f"[{ref_num}] {ref_text}")
                run.font.size = Pt(9)

    doc.save(OUT_DOCX)
    print(f"Word document saved to: {OUT_DOCX}")
    print(f"Total pages estimate: ~{section_counter} sections, {ref_num} references")


if __name__ == '__main__':
    build_docx()
