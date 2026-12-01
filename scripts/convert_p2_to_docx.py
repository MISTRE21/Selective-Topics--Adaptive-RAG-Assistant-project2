import re
from pathlib import Path
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
report_md_path = PROJECT_ROOT / "reports" / "PROJECT2_REPORT.md"
output_docx_path = PROJECT_ROOT / "Project2_Report.docx"
figs_dir = PROJECT_ROOT / "reports" / "figures"

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def add_formatted_paragraph(doc_or_cell, text, style=None):
    p = doc_or_cell.add_paragraph(style=style)
    tokens = re.split(r'(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)', text)
    for token in tokens:
        if token.startswith('`') and token.endswith('`'):
            run = p.add_run(token[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(180, 40, 100)
        elif token.startswith('**') and token.endswith('**'):
            run = p.add_run(token[2:-2])
            run.bold = True
        elif token.startswith('*') and token.endswith('*'):
            run = p.add_run(token[1:-1])
            run.italic = True
        else:
            p.add_run(token)
    return p

def convert():
    if not report_md_path.exists():
        print(f"Report file not found: {report_md_path}")
        return

    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(1)
        s.bottom_margin = Inches(1)
        s.left_margin = Inches(1)
        s.right_margin = Inches(1)

    content = report_md_path.read_text(encoding="utf-8")
    lines = content.splitlines()

    in_code = False
    code_lines = []
    in_table = False
    table_rows = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.4)
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(6)
                run = p.add_run("\n".join(code_lines))
                run.font.name = 'Consolas'
                run.font.size = Pt(8.5)
                run.font.color.rgb = RGBColor(40, 40, 40)
                code_lines = []
                in_code = False
            else:
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if all(re.match(r"^:?-+:?$", c) for c in cells):
                continue
            table_rows.append(cells)
            in_table = True
            continue
        else:
            if in_table and table_rows:
                num_cols = max(len(r) for r in table_rows)
                tbl = doc.add_table(rows=len(table_rows), cols=num_cols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl.style = 'Table Grid'

                for r_idx, row in enumerate(table_rows):
                    for c_idx, cell_val in enumerate(row):
                        cell = tbl.cell(r_idx, c_idx)
                        cell.paragraphs[0].text = ""
                        add_formatted_paragraph(cell, cell_val)
                        if r_idx == 0:
                            set_cell_background(cell, "2D3748")
                            for r in cell.paragraphs[0].runs:
                                r.font.bold = True
                                r.font.color.rgb = RGBColor(255, 255, 255)
                        elif r_idx % 2 == 1:
                            set_cell_background(cell, "F7FAFC")
                
                p_space = doc.add_paragraph()
                p_space.paragraph_format.space_after = Pt(6)
                table_rows = []
                in_table = False

        if not stripped:
            continue

        if stripped.startswith("# "):
            title_text = stripped[2:].strip()
            p = doc.add_paragraph()
            run = p.add_run(title_text)
            run.bold = True
            run.font.size = Pt(20)
            run.font.color.rgb = RGBColor(26, 32, 44)
            p.paragraph_format.space_after = Pt(4)
            continue

        if stripped.startswith("## "):
            h_text = stripped[3:].strip()
            h = doc.add_heading(level=1)
            run = h.add_run(h_text)
            run.font.size = Pt(14)
            run.font.color.rgb = RGBColor(45, 55, 72)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(4)

            # Insert Figures if under Section 4 / 5
            if "Empirical Comparison Across 3 Seeds" in h_text:
                fig1 = figs_dir / "p2_learning_curves.png"
                fig2 = figs_dir / "p2_seed_comparison.png"
                if fig1.exists():
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(8)
                    p_img.paragraph_format.space_after = Pt(2)
                    doc.add_picture(str(fig1), width=Inches(6.0))
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r_cap = p_cap.add_run("Figure 1: Multi-Seed Learning Curves (Cumulative Reward vs 150 Steps)")
                    r_cap.font.size = Pt(9)
                    r_cap.italic = True
                if fig2.exists():
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(8)
                    p_img.paragraph_format.space_after = Pt(2)
                    doc.add_picture(str(fig2), width=Inches(6.0))
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r_cap = p_cap.add_run("Figure 2: Mean Held-Out Reward Comparison Across 3 Random Seeds")
                    r_cap.font.size = Pt(9)
                    r_cap.italic = True
            elif "Reward-Hacking Analysis" in h_text:
                fig3 = figs_dir / "p2_reward_hacking.png"
                if fig3.exists():
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(8)
                    p_img.paragraph_format.space_after = Pt(2)
                    doc.add_picture(str(fig3), width=Inches(6.0))
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r_cap = p_cap.add_run("Figure 3: Reward Hacking Analysis - Unconstrained Hacked vs Guarded Agent")
                    r_cap.font.size = Pt(9)
                    r_cap.italic = True
            continue

        if stripped.startswith("### "):
            h_text = stripped[4:].strip()
            h = doc.add_heading(level=2)
            run = h.add_run(h_text)
            run.font.size = Pt(12)
            run.font.color.rgb = RGBColor(74, 85, 104)
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(3)
            continue

        if stripped == "---":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            continue

        if stripped.startswith("- "):
            bullet_text = stripped[2:].strip()
            add_formatted_paragraph(doc, bullet_text, style='List Bullet')
            continue

        if re.match(r"^\d+\.\s+", stripped):
            num_text = re.sub(r"^\d+\.\s+", "", stripped)
            add_formatted_paragraph(doc, num_text, style='List Number')
            continue

        add_formatted_paragraph(doc, stripped)

    doc.save(str(output_docx_path))
    # Also copy to parent scratch folder
    doc.save(str(PROJECT_ROOT.parent / "Project2_Report.docx"))
    print(f"SUCCESS: Saved Project 2 Word document to {output_docx_path}")

if __name__ == "__main__":
    convert()
