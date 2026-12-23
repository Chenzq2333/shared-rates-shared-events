"""Cross-check SO-920 in two public sources without assuming a shared crash ID.

Use --download to read the DGT workbook into memory, or --dgt-xlsx PATH to
check a local copy. Only the selected fields and source checksums are saved.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROAD = "SO-920"
REGIONAL = HERE.parent / "raw" / "accidentalidad_carretaras.csv"
JUNTA_URL = "https://datosabiertos.jcyl.es/web/jcyl/risp/es/transporte/accidentalidad-carreteras/1284967604431.csv"
JUNTA_SHA = "859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4"
DGT_URL = "https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/24h/TABLA_ACCIDENTES_23.XLSX"
DGT_SHA = "d46c80382cb1d6655111735decfade72fe85b97abc315a9584e2c291f81f1e8b"
SHEET = "ACCIDENTES_23"
ROAD_FIELDS = ("CARRETERA", "CARRETERA_CRUCE")
FIELDS = ("ID_ACCIDENTE", "ANYO", "MES", *ROAD_FIELDS, "TOTAL_VEHICULOS",
          "TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H", "TOTAL_VICTIMAS_24H",
          "TOTAL_MU30DF", "TOTAL_HG30DF", "TOTAL_HL30DF", "TOTAL_VICTIMAS_30DF")


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Source differs from the archived version.")
    return io.BytesIO(data)


def road_code(value):
    return re.sub("[^A-Z0-9]", "", str(value or "").upper())


def regional():
    stream = checked(REGIONAL.read_bytes(), JUNTA_SHA)
    source = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter=";")
    row, = [r for r in source if r["AÑO"] == "2023" and r["NOMBRE"] == ROAD]
    return {"source": JUNTA_URL, "sha256": JUNTA_SHA, "AÑO": 2023, "NOMBRE": ROAD,
            **{k: int(float(row[k])) for k in ("ASV", "ACV", "MUERTOS", "HERIDOS")}}


def national(data):
    from openpyxl import load_workbook

    workbook = load_workbook(checked(data, DGT_SHA), read_only=True, data_only=True)
    try:
        rows = workbook[SHEET].values
        index = {name: j for j, name in enumerate(next(rows))}
        matches = []
        seen = 0
        for row in rows:
            if row[index["ID_ACCIDENTE"]] is None:
                continue
            if row[index["ANYO"]] != 2023:
                raise ValueError("Unexpected year in the DGT sheet.")
            seen += 1
            if any(road_code(row[index[k]]) == road_code(ROAD) for k in ROAD_FIELDS):
                matches.append({k: row[index[k]] for k in FIELDS})
    finally:
        workbook.close()
    return {"source": DGT_URL, "sha256": DGT_SHA, "sheet": SHEET,
            "filter": "CARRETERA or CARRETERA_CRUCE equals SO920 after uppercasing and removing non-alphanumerics",
            "crash_records_read": seen, "matched_rows": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Read the public DGT file into memory.")
    source.add_argument("--dgt-xlsx", type=Path, help="Path to a previously downloaded workbook.")
    parser.add_argument("--output", type=Path, default=HERE / "so920.json")
    args = parser.parse_args()
    local = regional()
    if args.download:
        with urlopen(DGT_URL, timeout=120) as response:
            data = response.read()
    else:
        data = args.dgt_xlsx.read_bytes()
    national_rows = national(data)
    match, = national_rows["matched_rows"]
    counts = (local["ACV"], local["MUERTOS"], local["HERIDOS"])
    for suffix in ("24H", "30DF"):
        deaths = match["TOTAL_MU" + suffix]
        injuries = match["TOTAL_HG" + suffix] + match["TOTAL_HL" + suffix]
        if (1, deaths, injuries) != counts or match["TOTAL_VICTIMAS_" + suffix] != deaths + injuries:
            raise ValueError("The national and regional counts disagree.")
    result = {"regional": local, "national": national_rows,
              "comparison": "Both DGT horizons agree with the regional counts for this road and year. The regional table has no crash ID."}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
