"""Office MCP: reads and edits Word and Excel files without opening Word or Excel."""

from docx import Document
from mcp.server.fastmcp import FastMCP
from openpyxl import Workbook, load_workbook

from talktoyourpc.servers.guards import checked_path

mcp = FastMCP("office")


def _save(document, path):
    try:
        document.save(path)
    except PermissionError as error:
        raise PermissionError(
            f"{path.name} is open in another app. Close it, then try again."
        ) from error


@mcp.tool()
def word_create(path: str, title: str = "") -> str:
    """Create a new Word document, optionally starting with a title."""
    target = checked_path(path)
    if target.exists():
        raise FileExistsError(f"{target.name} already exists.")
    document = Document()
    if title:
        document.add_heading(title, level=1)
    _save(document, target)
    return f"Created {target}"


@mcp.tool()
def word_read(path: str) -> str:
    """Read a Word document. Each paragraph is numbered, starting at 1."""
    document = Document(checked_path(path))
    lines = [f"{n}. {p.text}" for n, p in enumerate(document.paragraphs, 1) if p.text.strip()]
    return "\n".join(lines) or "(the document is empty)"


@mcp.tool()
def word_append(path: str, text: str, heading: bool = False) -> str:
    """Add a paragraph, or a heading, at the end of a Word document."""
    target = checked_path(path)
    document = Document(target)
    if heading:
        document.add_heading(text, level=2)
    else:
        document.add_paragraph(text)
    _save(document, target)
    return f"Added to {target.name}"


@mcp.tool()
def word_replace(path: str, find: str, replace: str) -> str:
    """Replace text in every paragraph of a Word document. Says how many were changed."""
    target = checked_path(path)
    document = Document(target)
    changed = 0
    for paragraph in document.paragraphs:
        if find in paragraph.text:
            paragraph.text = paragraph.text.replace(find, replace)
            changed += 1
    _save(document, target)
    return f"Changed {changed} paragraph(s) in {target.name}"


@mcp.tool()
def excel_create(path: str, sheet: str = "Sheet1") -> str:
    """Create a new Excel workbook with one sheet."""
    target = checked_path(path)
    if target.exists():
        raise FileExistsError(f"{target.name} already exists.")
    workbook = Workbook()
    workbook.active.title = sheet
    _save(workbook, target)
    return f"Created {target}"


@mcp.tool()
def excel_read(path: str, sheet: str = "", max_rows: int = 50) -> str:
    """Read an Excel sheet as rows of cells. Leave sheet empty for the first sheet."""
    workbook = load_workbook(checked_path(path), read_only=True, data_only=True)
    worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
    rows = []
    for number, row in enumerate(worksheet.iter_rows(values_only=True), 1):
        if number > max_rows:
            rows.append(f"... more rows after {max_rows}")
            break
        rows.append(f"{number}: " + " | ".join("" if cell is None else str(cell) for cell in row))
    workbook.close()
    return f"Sheet {worksheet.title}\n" + ("\n".join(rows) or "(empty)")


@mcp.tool()
def excel_write(path: str, cell: str, value: str, sheet: str = "") -> str:
    """Write one value into a cell such as B3. Numbers are stored as numbers."""
    target = checked_path(path)
    workbook = load_workbook(target)
    worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
    worksheet[cell] = _number_or_text(value)
    _save(workbook, target)
    return f"{worksheet.title}!{cell} = {value}"


@mcp.tool()
def excel_append_row(path: str, values: list[str], sheet: str = "") -> str:
    """Add a row of values under the last row of a sheet."""
    target = checked_path(path)
    workbook = load_workbook(target)
    worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
    worksheet.append([_number_or_text(value) for value in values])
    _save(workbook, target)
    return f"Added row {worksheet.max_row} to {worksheet.title}"


def _number_or_text(value: str):
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


if __name__ == "__main__":
    mcp.run()
