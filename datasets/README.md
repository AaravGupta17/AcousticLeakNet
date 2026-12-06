# datasets/

The data in this folder is **not in git** (about 30 GB, 116,820 files). The only files
in git are this README and `MANIFEST.csv`, which lists every file with its size and
SHA-256 checksum.

## Download everything

The whole folder is archived on Zenodo as `datasets.rar` (31.6 GB), record
[10.5281/zenodo.24904955](https://doi.org/10.5281/zenodo.24904955), CC BY 4.0:

```
python scripts/download_datasets.py                  # download, extract, verify every file
python scripts/download_datasets.py --delete-archive # same, then remove datasets.rar
```

The download resumes if interrupted. It needs about 62 GB free disk while it runs.
This is the only way to get the exact `NetworkList/` used for the results (see notes below).

## What is in it

| Folder | Size | What it is | How to get it |
|---|---|---|---|
| `NetworkList/Network_1` … `Network_9` | ~24 GB | EPANET hydraulic simulation CSVs | Rebuild: `scripts/inptocsv.py` (Networks 1–8, from `data/inp/`) and `scripts/mend_to_csv.py` (Network 9) |
| `NetworkList/NetworkMend/` | small | `mend.csv` | Not confirmed which script made this; it may be an older output of `scripts/mend_to_csv.py` |
| `Accelerometer/`, `Hydrophone/`, `Dynamic Pressure Sensor/` | ~3.7 GB | Mendeley leak-detection testbed recordings (Aghashahi, Sela & Banks, *Data in Brief* 48, 109148, 2023) | Mendeley Data, doi:10.17632/tbrnp6vrnj.1 (or the Zenodo archive above) |
| `public/hongkong/` | ~250 MB | Hong Kong buried-network recordings (doi:10.17632/hkn8mxcjyz.1, CC BY 4.0) | `python scripts/download_public_data.py hongkong` |
| `public/dongguan/` | ~20 MB | Dongguan clips (doi:10.5281/zenodo.18631450, CC BY 4.0) | `python scripts/download_public_data.py dongguan` |
| `public/sheffield/` | ~1.9 GB | Sheffield CID lab (doi:10.15131/shef.data.32229270.v1, CC BY 4.0) | `python scripts/download_public_data.py sheffield` |

Sizes are approximate: they are folder totals from the machine that made the manifest.

Notes:
- Mendeley **Branched no-leak** recordings were used as synthesiser background noise.
  The clean real-data test set is **Looped only** (see `AGENTS.md`).
- `scripts/inptocsv.py` samples leak scenarios with an unseeded RNG, so a rebuilt
  `NetworkList/` will not match the manifest byte-for-byte. The manifest records the exact copy used.

## Check a copy you got some other way

```
python scripts/make_dataset_manifest.py --check          # compare ./datasets to MANIFEST.csv
python scripts/make_dataset_manifest.py                  # regenerate MANIFEST.csv
```
