"""Small XLSX writer using only Python's standard library."""
from __future__ import annotations

import math
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape


def _column(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _sheet(rows: list[list]) -> str:
    lines = [_XML,
             '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
    for row_index, row in enumerate(rows, 1):
        cells = []
        for col_index, value in enumerate(row, 1):
            if value is None:
                continue
            address = f"{_column(col_index)}{row_index}"
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                cells.append(f'<c r="{address}"><v>{value}</v></c>')
            else:
                text = escape(str(value))
                cells.append(f'<c r="{address}" t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>')
        lines.append(f'<row r="{row_index}">{"".join(cells)}</row>')
    lines.append('</sheetData></worksheet>')
    return "".join(lines)


_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_OFFICE_RELATIONS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_SHEET_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml"


def write_xlsx(path: Path, sheets: list[tuple[str, list[list]]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    content_types = [_XML,
                     f'<Types xmlns="{_PACKAGE}/content-types">',
                     '<Default Extension="rels" '
                     'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
                     '<Default Extension="xml" ContentType="application/xml"/>',
                     f'<Override PartName="/xl/workbook.xml" ContentType="{_SHEET_TYPE}.sheet.main+xml"/>']
    for index in range(1, len(sheets) + 1):
        content_types.append(f'<Override PartName="/xl/worksheets/sheet{index}.xml" '
                             f'ContentType="{_SHEET_TYPE}.worksheet+xml"/>')
    content_types.append('</Types>')
    workbook = [_XML,
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" ',
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>']
    relations = [_XML,
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for index, (name, _) in enumerate(sheets, 1):
        workbook.append(f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>')
        relations.append(f'<Relationship Id="rId{index}" Type="{_OFFICE_RELATIONS}/worksheet" '
                         f'Target="worksheets/sheet{index}.xml"/>')
    workbook.append('</sheets></workbook>')
    relations.append('</Relationships>')
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', ''.join(content_types))
        archive.writestr('_rels/.rels',
                         f'{_XML}<Relationships xmlns="{_PACKAGE}/relationships">'
                         f'<Relationship Id="rId1" Type="{_OFFICE_RELATIONS}/officeDocument" '
                         'Target="xl/workbook.xml"/></Relationships>')
        archive.writestr('xl/workbook.xml', ''.join(workbook))
        archive.writestr('xl/_rels/workbook.xml.rels', ''.join(relations))
        for index, (_, rows) in enumerate(sheets, 1):
            archive.writestr(f'xl/worksheets/sheet{index}.xml', _sheet(rows))
    return path
