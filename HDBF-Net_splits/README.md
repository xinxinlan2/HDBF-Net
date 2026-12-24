# HDBF-Net | Spatial splits

Fixed tile assignments for *HDBF-Net: Joint Building Footprint, Contour, and Height Estimation from Optical-SAR Imagery*. These are the study partitions, not official challenge splits. Use them with [HDBF-Net](https://github.com/xinxinlan2/HDBF-Net).

| Dataset | Candidate tiles | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFC2023 Track 2 | 1773 | 1290 | 184 | 171 | 128 |
| SpaceNet 6 + AHN | 2846 | 1645 | 349 | 330 | 522 |

Split whole tiles before cropping or augmentation. Use validation for model selection and reserve test for evaluation. The excluded lists are for auditing only. No source imagery, derived rasters, model weights or predictions are distributed here.

## DFC2023 Track 2

Place the dfc23_newsplit directory under the DFC2023 data root, or pass its location via --split-dir. The loader reads train.txt, val.txt and test.txt, one TIFF filename per line. The files are byte-identical to the training inputs. See excluded.txt, city_counts.csv and split_manifest.csv for exclusions, counts by city and tile bounds in each city's projected CRS.

Spatial holdouts within cities account for tile overlap, matching annotation groups and exact RGB duplicates, with no additional buffer. Sao Luis and Sydney are training-only. [Source dataset](https://www.grss-ieee.org/community/technical-committees/2023-ieee-grss-data-fusion-contest/).

## SpaceNet 6 + AHN

Copy the splits directory into processed_height_dense under the SpaceNet 6 data root. The loader reads train.csv, val.csv and test.csv, not the TXT files. Each companion TXT lists the same tile keys in CSV row order. Paths are relative to the SpaceNet 6 data root, which contains AOI_11_Rotterdam and processed_height_dense. The loader also requires the prepared mask, contour, height, valid_height and instance rasters with the listed filenames. The manifests alone do not generate these labels.

The candidate pool consists of matched RGB, SAR and building annotation triplets in Rotterdam. In EPSG:32631 the west-to-east bands are train, validation and test. The cuts are at 594642.6508771982 m and 595713.5423208218 m easting, without an extra buffer. The dropped_gap files contain 510 tiles that cross a cut and 12 more removed to avoid shared building IDs across subsets. They are not a fourth evaluation set. [SpaceNet 6](https://spacenet.ai/sn6-challenge/) | [AHN](https://www.ahn.nl/dataroom).

## Verification

checksums.csv covers the six train, validation and test inputs. The original file hashes were verified against the final training configurations. The SpaceNet 6 CSVs use portable paths and omit per-tile label statistics, so their release file hashes differ from the original hashes. Tile keys and row order are unchanged. For ordered_ids_sha256, join the DFC filenames or SpaceNet key values with LF, append a final LF, encode as UTF-8 without BOM and compute SHA-256. Keep the included .gitattributes to avoid Git line-ending conversion.
