"""Builds the state panel the agents analyse, from two public sources.

Employment, establishments and pay: BLS Quarterly Census of Employment and
Wages, annual averages by industry. Each yearly archive is large, so only the
three members needed are read, with HTTP range requests. Minimum wages: the
historical state data of Vaghul and Zipperer (release v1.4.0, CC0).

Nothing downloaded is committed. ``data_pins.json`` holds the SHA-256 of every
source file and of the finished panel; a later build must reproduce them.
"""

import hashlib
import io
import json
import os
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

YEARS = range(1990, 2023)
N_STATES = 51
QCEW_URL = "https://data.bls.gov/cew/data/files/{year}/csv/{year}_annual_by_industry.zip"
MW_URL = (
    "https://github.com/benzipperer/historicalminwage/releases/download/"
    "v1.4.0/mw_state_excel.zip"
)
MW_SHA256 = "d4ad1df8edf10b8f73bd4edf1b60919b15a5a1479b1e754525c2ee29556edd15"
# QCEW industry code -> column suffix
INDUSTRIES = {"10": "total", "44-45": "retail", "72": "food_accom"}
MEASURES = {
    "annual_avg_emplvl": "emp",
    "annual_avg_estabs_count": "estabs",
    "avg_annual_pay": "avg_pay",
}
MW_COLUMNS = {
    "State FIPS Code": "state_fips",
    "Name": "state",
    "State Abbreviation": "state_abbr",
    "Year": "year",
    "Annual Federal Average": "federal_mw",
    # The source applies the federal floor day by day before averaging, so this
    # is the minimum in force, not a minimum set by the state.
    "Annual State Average": "effective_mw",
}
COLUMNS = [
    "state_fips",
    "state",
    "state_abbr",
    "year",
    "federal_mw",
    "effective_mw",
] + [f"{m}_{i}" for i in INDUSTRIES.values() for m in MEASURES.values()]


class PanelError(RuntimeError):
    """The sources do not give the panel the protocol describes."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class _RangeFile(io.RawIOBase):
    """A seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as response:
            self.length = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: offset, 1: self.position + offset, 2: self.length + offset}[whence]
        return self.position

    def readinto(self, buffer):
        if self.position >= self.length:
            return 0
        last = min(self.position + len(buffer), self.length) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{last}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def download(cache):
    """Fetch what is missing into ``cache``; return ``{file name: path}``."""
    os.makedirs(cache, exist_ok=True)
    paths = {"mw_state_excel.zip": os.path.join(cache, "mw_state_excel.zip")}
    for year in YEARS:
        for code in INDUSTRIES:
            name = f"qcew_{year}_{code}.csv"
            paths[name] = os.path.join(cache, name)

    def save(path, data):
        with open(path + ".part", "wb") as fh:
            fh.write(data)
        os.replace(path + ".part", path)

    if not os.path.exists(paths["mw_state_excel.zip"]):
        with urllib.request.urlopen(MW_URL, timeout=120) as response:
            save(paths["mw_state_excel.zip"], response.read())

    def one_year(year):
        wanted = {c: paths[f"qcew_{year}_{c}.csv"] for c in INDUSTRIES}
        wanted = {c: p for c, p in wanted.items() if not os.path.exists(p)}
        if not wanted:
            return
        remote = io.BufferedReader(_RangeFile(QCEW_URL.format(year=year)), 1 << 20)
        with zipfile.ZipFile(remote) as archive:
            for code, path in wanted.items():
                pattern = re.compile(rf"annual {re.escape(code)} ")
                members = [n for n in archive.namelist() if pattern.search(n)]
                if len(members) != 1:
                    raise PanelError(f"{year} {code}: expected one file, found {members}")
                save(path, archive.read(members[0]))

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one_year, YEARS))
    return paths


def read_qcew(source, code):
    """State rows of one QCEW industry file: FIPS code and the three measures."""
    import pandas as pd

    keys = ["area_fips", "own_code", "agglvl_code", "disclosure_code"]
    table = pd.read_csv(source, dtype={k: str for k in keys}, low_memory=False)
    level = "51" if code == "10" else "54"
    rows = table[
        table["area_fips"].str.endswith("000")
        & table["area_fips"].str[:2].between("01", "56")
        & (table["own_code"] == "5")
        & (table["agglvl_code"] == level)
    ]
    if (rows["disclosure_code"] == "N").any():
        raise PanelError(f"industry {code}: suppressed cells")
    suffix = INDUSTRIES[code]
    out = rows[list(MEASURES)].rename(columns={k: f"{v}_{suffix}" for k, v in MEASURES.items()})
    out.insert(0, "state_fips", rows["area_fips"].str[:2])
    return out.reset_index(drop=True)


def read_minimum_wage(source):
    import pandas as pd

    table = pd.read_excel(source)
    out = table[list(MW_COLUMNS)].rename(columns=MW_COLUMNS)
    out["state_fips"] = out["state_fips"].astype(int).map("{:02d}".format)
    out["year"] = out["year"].astype(int)
    for column in ("federal_mw", "effective_mw"):
        out[column] = out[column].astype(float).round(4)
    if (out["effective_mw"] < out["federal_mw"]).any():
        raise PanelError("a minimum wage in force below the federal one")
    return out


def assemble(minimum_wage, qcew, years=YEARS, n_states=N_STATES):
    """Join the sources. ``qcew`` maps ``(year, code)`` to ``read_qcew`` output."""
    import pandas as pd

    panel = minimum_wage[minimum_wage["year"].isin(list(years))]
    for code in INDUSTRIES:
        parts = [qcew[(year, code)].assign(year=year) for year in years]
        panel = panel.merge(
            pd.concat(parts), on=["state_fips", "year"], how="inner", validate="one_to_one"
        )
    panel = panel[COLUMNS].sort_values(["state_fips", "year"]).reset_index(drop=True)
    expected = n_states * len(list(years))
    if len(panel) != expected:
        raise PanelError(f"{len(panel)} rows, expected {expected}")
    if panel.isna().any().any():
        raise PanelError("missing values in the panel")
    return panel


def build(cache, out_path):
    """Download, assemble and write the panel; return its pins."""
    paths = download(cache)
    pins = {}
    for name, path in sorted(paths.items()):
        with open(path, "rb") as fh:
            pins[name] = sha256(fh.read())
    if pins["mw_state_excel.zip"] != MW_SHA256:
        raise PanelError("the minimum-wage file differs from the one checked in planning")
    with zipfile.ZipFile(paths["mw_state_excel.zip"]) as archive:
        member = [n for n in archive.namelist() if n.endswith("mw_state_annual.xlsx")][0]
        minimum_wage = read_minimum_wage(io.BytesIO(archive.read(member)))
    qcew = {
        (year, code): read_qcew(paths[f"qcew_{year}_{code}.csv"], code)
        for year in YEARS
        for code in INDUSTRIES
    }
    panel = assemble(minimum_wage, qcew)
    text = panel.to_csv(index=False, lineterminator="\n").encode("utf-8")
    with open(out_path, "wb") as fh:
        fh.write(text)
    return {"sources": pins, "panel": sha256(text), "rows": len(panel)}


def check_pins(pins, pins_path, section="data"):
    """Write the pins on the first build; afterwards they must match."""
    stored = {}
    if os.path.exists(pins_path):
        with open(pins_path, encoding="utf-8") as fh:
            stored = json.load(fh)
    if section in stored:
        if stored[section] != pins:
            changed = [k for k in pins if pins[k] != stored[section].get(k)]
            raise PanelError(f"{section} differs from data_pins.json: {changed}")
        return "matches data_pins.json"
    stored[section] = pins
    with open(pins_path, "w", encoding="utf-8") as fh:
        json.dump(stored, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return "pins written"
