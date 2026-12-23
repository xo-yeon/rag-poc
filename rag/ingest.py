"""Load the public nutrition data in data/public/ into Neon (python -m rag.ingest)."""

import json
from pathlib import Path

import openpyxl

from rag import store

PUBLIC = store.ROOT / "data" / "public"
LICENSE_URL = "https://www.kogl.or.kr/info/licenseType1.do"
SHEET = "국가표준식품성분 Database 10.4"
CODE_SHEET = "부록2)식품코드,국문명,영문명,학명 정보 "
EMBED_CHARS = 700  # the encoder reads ~512 tokens: name, code and the main nutrients come first


def label(value):
    return " ".join(str(value).split())


def food_rows(path, meta):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    codes = {}
    for row in workbook[CODE_SHEET].iter_rows(min_row=2, values_only=True):
        if row[0] is not None and row[1]:
            codes[row[0]] = (row[1], row[3] or "")
    rows = workbook[SHEET].iter_rows(values_only=True)
    group, header, unit = next(rows), next(rows), next(rows)
    names = [label(h or g or "") for h, g in zip(header, group)]
    units = [label(u or "") for u in unit]
    basis = meta.get("standard_basis", "가식부 100 g")
    for number, row in enumerate(rows, start=4):
        if row[3] is None:
            continue
        code, english = codes.get(row[0], ("", ""))
        values = []
        for index in range(5, len(row)):
            value = row[index]
            if value is None or (isinstance(value, str) and not value.strip()) or not names[index]:
                continue  # blank means not measured, never zero
            values.append(f"{names[index]} {value}{units[index]}")
        head = f"{label(row[3])} (식품군 {label(row[2])}, 출처 {label(row[4] or '')})"
        if code:
            head += f" · 식품코드 {code}"
        if english:
            head += f" · {label(english)}"
        text = f"{head}\n{basis} 당: " + ", ".join(values)
        yield f"행 {number}" + (f" · {code}" if code else ""), text


def main():
    documents, chunks = [], []
    for source in sorted(PUBLIC.glob("*.source.json")):
        path = source.parent / source.name.removesuffix(".source.json")
        meta = json.loads(source.read_text(encoding="utf-8"))
        documents.append({
            "id": path.name, "title": meta["title"], "publisher": meta["publisher"],
            "published_at": meta["edition"], "url": meta["url"],
            "license": meta["license"], "license_url": LICENSE_URL,
        })
        if path.suffix == ".xlsx":
            pieces = list(food_rows(path, meta))
        else:
            body = path.read_text(encoding="utf-8")
            pieces = [(f"청크 {n}", chunk) for n, chunk in enumerate(store.chunk_text(body), start=1)]
        for ordinal, (locator, text) in enumerate(pieces, start=1):
            chunks.append({
                "document_id": path.name, "ordinal": ordinal, "locator": locator, "text": text,
                "embed_text": f"{meta['title']}\n{text}"[:EMBED_CHARS],
            })
        print(f"{path.name}: {len(pieces)}개", flush=True)
    store.write_index(documents, chunks)


if __name__ == "__main__":
    main()
