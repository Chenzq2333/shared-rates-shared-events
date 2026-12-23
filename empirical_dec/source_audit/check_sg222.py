"""Compare the published regional SG-222 road-year row with named DGT crashes."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
REGIONAL_CSV = HERE.parent / "raw" / "accidentalidad_carretaras.csv"
REGIONAL_URL = "https://datosabiertos.jcyl.es/web/jcyl/risp/es/transporte/accidentalidad-carreteras/1284967604431.csv"
REGIONAL_SHA = "859ea0f1d72565809bab0383011c6ad9720cf15a8b33fe46544e0f2bd3094ad4"
DGT_XLSX = "https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/24h/TABLA_ACCIDENTES_21.xlsx"
DGT_SHA = "10b66377ef87c3050260f49deda8f5eaffec4e50477a9bfe2d81ff8b3301d68c"
ROAD = "SG-222"
YEARS = (2016, 2021, 2022, 2023)
DGT_FIELDS = (
    "ID_ACCIDENTE", "ANYO", "MES", "COD_PROVINCIA", "CARRETERA", "KM", "CARRETERA_CRUCE",
    "TOTAL_MU24H", "TOTAL_HG24H", "TOTAL_HL24H", "TOTAL_VICTIMAS_24H",
    "TOTAL_MU30DF", "TOTAL_HG30DF", "TOTAL_HL30DF", "TOTAL_VICTIMAS_30DF",
)


def verify_digest(data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Source SHA-256 changed: expected {expected}, got {actual}")


def check_region():
    data = REGIONAL_CSV.read_bytes()
    verify_digest(data, REGIONAL_SHA)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"))
    extract, audits = [], {}
    for year in YEARS:
        group = [r for r in rows if int(r["AÑO"]) == year]
        totals = dict(roads=len(group), IP_recovers_ACV=0, IP_recovers_ASV=0,
                      IAT_recovers_total_crashes=0, ACV_exceeds_casualties=0,
                      zero_ACV_with_positive_casualties=0, outside_support_using_ASV=0)
        for row in group:
            asv, acv, injured, dead = (int(float(row[k])) for k in ("ASV", "ACV", "HERIDOS", "MUERTOS"))
            casualties = injured + dead
            scale = 365 * float(row["LONG."]) * float(row["IMD"]) / 1e8
            ip_count, iat_count = float(row["IP"]) * scale, float(row["IAT"]) * scale
            # The index can round in the release. This tolerance is in reconstructed crash counts.
            totals["IP_recovers_ACV"] += abs(ip_count - acv) < 1e-7
            totals["IP_recovers_ASV"] += abs(ip_count - asv) < 1e-7
            totals["IAT_recovers_total_crashes"] += abs(iat_count - acv - asv) < 1e-7
            totals["ACV_exceeds_casualties"] += acv > casualties
            totals["zero_ACV_with_positive_casualties"] += acv == 0 and casualties > 0
            totals["outside_support_using_ASV"] += casualties < asv or (asv == 0 and casualties > 0)
            if row["NOMBRE"] == ROAD and year >= 2021:
                extract.append(dict(fields=row, IP_implied_crashes=ip_count,
                                    IAT_implied_total_crashes=iat_count))
        audits[str(year)] = totals
    return dict(source=REGIONAL_URL, sha256=REGIONAL_SHA, all_road_counts=audits, matched_rows=extract)


def road_code(value):
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def check_events(data):
    verify_digest(data, DGT_SHA)
    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        rows = workbook["ACCIDENTES_21"].values
        column = {name: j for j, name in enumerate(next(rows))}
        target = road_code(ROAD)
        seen, matches = 0, []
        for row in rows:
            if row[column["ID_ACCIDENTE"]] is None:
                continue
            if row[column["ANYO"]] != 2021:
                raise ValueError("Unexpected year in the DGT crash file")
            seen += 1
            if target in (road_code(row[column["CARRETERA"]]), road_code(row[column["CARRETERA_CRUCE"]])):
                matches.append({k: row[column[k]] for k in DGT_FIELDS})
    finally:
        workbook.close()
    return dict(source=DGT_XLSX, sha256=DGT_SHA, crash_records_read=seen, matched_rows=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--dgt-xlsx", type=Path, help="Local copy of the original DGT workbook")
    origin.add_argument("--download", action="store_true", help="Read the public DGT workbook into memory")
    parser.add_argument("--output", type=Path, default=HERE / "sg222.json")
    args = parser.parse_args()
    if args.download:
        with urlopen(DGT_XLSX, timeout=90) as response:
            data = response.read()
    else:
        data = args.dgt_xlsx.read_bytes()
    audit = dict(regional=check_region(), national=check_events(data))
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
