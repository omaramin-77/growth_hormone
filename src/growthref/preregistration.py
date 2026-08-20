"""Frozen pre-registration survey tables, as locked before any model was fitted.

Both tables are counts recorded at pre-registration time, not recomputed quantities: the
sensitivity analysis S7 and the design checks are defined against these values, so they must
stay fixed even as the cascade is regenerated. They are held here rather than read from a file
so that the specification cannot drift from the code that applies it.
"""

from __future__ import annotations

import pandas as pd

#: survey, year, decision, usable_haz_n, reduced_complete_n, full_complete_n
DHS_ROWS: list[tuple] = [
    ('CO72', 2015, 'EXCLUDED', 0, 0, 0),
    ('DR6A', 2013, 'EXCLUDED', 777, 776, 772),
    ('ID71', 2017, 'EXCLUDED', 0, 0, 0),
    ('KK42', 1999, 'EXCLUDED', 583, 0, 0),
    ('KY61', 2012, 'EXCLUDED', 4016, 4016, 4007),
    ('MA43', 2003, 'EXCLUDED', 5681, 0, 0),
    ('PH82', 2022, 'EXCLUDED', 0, 0, 0),
    ('PG71', 2017, 'EXCLUDED', 3327, 3313, 0),
    ('AM72', 2016, 'TRAIN', 1579, 1577, 1571),
    ('BJ71', 2017, 'TRAIN', 11669, 11669, 6112),
    ('BF81', 2021, 'TRAIN', 5730, 5730, 5722),
    ('BD81', 2022, 'TRAIN', 4105, 4105, 4103),
    ('BO51', 2008, 'TRAIN', 7716, 0, 0),
    ('CM71', 2018, 'TRAIN', 4497, 4497, 4487),
    ('DR61', 2013, 'TRAIN', 3187, 3186, 3167),
    ('EG61', 2014, 'TRAIN', 13682, 13673, 13627),
    ('ET8A', 2024, 'TRAIN', 5842, 5842, 5805),
    ('GH8C', 2022, 'TRAIN', 4405, 4405, 4402),
    ('GN71', 2018, 'TRAIN', 3466, 3466, 3443),
    ('GU71', 2015, 'TRAIN', 11744, 11739, 10877),
    ('HN62', 2012, 'TRAIN', 9973, 9973, 9950),
    ('HT71', 2017, 'TRAIN', 5621, 5621, 3751),
    ('IA7E', 2020, 'TRAIN', 205994, 205993, 204819),
    ('JO81', 2023, 'TRAIN', 4981, 4981, 4966),
    ('KE8C', 2022, 'TRAIN', 17327, 17327, 9071),
    ('KH82', 2021, 'TRAIN', 3797, 3797, 3792),
    ('MD81', 2021, 'TRAIN', 5778, 5778, 5774),
    ('ML8A', 2024, 'TRAIN', 13936, 13936, 7100),
    ('MM71', 2016, 'TRAIN', 4213, 4213, 4203),
    ('MZ81', 2022, 'TRAIN', 3733, 3733, 3718),
    ('MW81', 2024, 'TRAIN', 5413, 5121, 5078),
    ('NG8B', 2024, 'TRAIN', 9409, 9409, 9370),
    ('NP82', 2022, 'TRAIN', 2591, 2591, 2590),
    ('PK71', 2018, 'TRAIN', 4140, 4140, 4116),
    ('PE6I', 2012, 'TRAIN', 9213, 9213, 9197),
    ('RW91', 2025, 'TRAIN', 6715, 6715, 3320),
    ('SN8S', 2023, 'TRAIN', 4474, 4474, 0),
    ('SL7A', 2019, 'TRAIN', 4136, 4136, 4092),
    ('TJ81', 2023, 'TRAIN', 4820, 4820, 4816),
    ('TL71', 2016, 'TRAIN', 5905, 5905, 5874),
    ('TR71', 2018, 'TRAIN', 2093, 2093, 2087),
    ('TZ82', 2022, 'TRAIN', 4807, 4807, 4800),
    ('ZM81', 2024, 'TRAIN', 3810, 3810, 3802),
    ('ZW72', 2015, 'TRAIN', 4952, 4952, 4920),
]

#: survey, year, decision, usable_haz_n, reduced_complete_n
MICS_ROWS: list[tuple] = [
    ('ARG_2019_MICS6_v01_M', 2019, 'EXCLUDED', 5741, 0),
    ('BEN_2021_MICS6_v01_M', 2021, 'EXCLUDED', 12831, 12625),
    ('BGD_2019_MICS6_v01_M', 2019, 'EXCLUDED', 22091, 21869),
    ('BGD_2025_MICS7_v01_M', 2025, 'EXCLUDED', 22314, 22108),
    ('BLR_2019_MICS6_v01_M', 2019, 'EXCLUDED', 0, 0),
    ('DOM_2019_MICS6_v01_M', 2019, 'EXCLUDED', 8218, 8098),
    ('GHA_2017_MICS6_v01_M', 2017, 'EXCLUDED', 8674, 8601),
    ('HND_2019_MICS6_v01_M', 2019, 'EXCLUDED', 8163, 8086),
    ('JAM_2022_MICS6_v01_M', 2022, 'EXCLUDED', 0, 0),
    ('KGZ_2018_MICS6_v01_M', 2018, 'EXCLUDED', 3434, 3411),
    ('LAO_2017_MICS6_v01_M', 2017, 'EXCLUDED', 11361, 11122),
    ('MDG_2018_MICS6_v01_M', 2018, 'EXCLUDED', 12441, 12441),
    ('MKD(Roma Settlements)_2018_MICS6_v01_M', 2018, 'EXCLUDED', 623, 615),
    ('MNE(Roma Settlements)_2018_MICS6_v01_M', 2018, 'EXCLUDED', 432, 426),
    ('MWI_2019_MICS6_v01_M', 2019, 'EXCLUDED', 14937, 14767),
    ('NGA_2021_MICS6_v01_M', 2021, 'EXCLUDED', 0, 0),
    ('NPL_2019_MICS6_v01_M', 2019, 'EXCLUDED', 6469, 0),
    ('NPL_2024_MICS7_v01_M', 2024, 'EXCLUDED', 5730, 0),
    ('NRU_2023_MICS6_v01_M', 2023, 'EXCLUDED', 304, 0),
    ('PAK(Balochistan)_2019_MICS6_v01_M', 2019, 'EXCLUDED', 22597, 21521),
    ('PAK(Khyber Pakhtunkhwa)_2019_MICS6_v01_M', 2019, 'EXCLUDED', 22900, 22261),
    ('PAK(Punjab)_2017_MICS6_v01_M', 2017, 'EXCLUDED', 37912, 0),
    ('PAK(Sindh)_2018_MICS6_v01_M', 2018, 'EXCLUDED', 16747, 16322),
    ('QAT_2023_MICS6_v01_M', 2023, 'EXCLUDED', 0, 0),
    ('SLE_2017_MICS6_v01_M', 2017, 'EXCLUDED', 11446, 11205),
    ('SRB(Roma Settlements)_2019_MICS6_v01_M', 2019, 'EXCLUDED', 922, 913),
    ('THA_2019_MICS6_v01_M', 2019, 'EXCLUDED', 12595, 12284),
    ('TKM_2019_MICS6_v01_M', 2019, 'EXCLUDED', 3643, 3634),
    ('TON_2019_MICS6_v01_M', 2019, 'EXCLUDED', 1292, 1275),
    ('TTO_2022_MICS6_v01_M', 2022, 'EXCLUDED', 0, 0),
    ('TUN_2023_MICS6_v01_M', 2023, 'EXCLUDED', 0, 0),
    ('UZB_2021_MICS6_v01_M', 2021, 'EXCLUDED', 5514, 0),
    ('VNM_2020_MICS6_v01_M', 2020, 'EXCLUDED', 0, 0),
    ('XKX(Roma, Ashkali, and Egyptian Communities)_2019_MICS6_v01_M', 2019, 'EXCLUDED', 653, 0),
    ('ZWE_2019_MICS6_v01_M', 2019, 'EXCLUDED', 5964, 5931),
    ('AFG_2022_MICS6_v01_M', 2022, 'EXTERNAL_TEST', 31961, 31359),
    ('AZE_2023_MICS6_v01_M', 2023, 'EXTERNAL_TEST', 2430, 2422),
    ('CAF_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 8599, 8471),
    ('COD_2017_MICS6_v01_M', 2017, 'EXTERNAL_TEST', 20908, 20610),
    ('COM_2022_MICS6_v01_M', 2022, 'EXTERNAL_TEST', 4239, 4179),
    ('CRI_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 3131, 3120),
    ('CUB_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 5245, 5225),
    ('DZA_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 13903, 13723),
    ('FJI_2021_MICS6_v01_M', 2021, 'EXTERNAL_TEST', 2000, 1959),
    ('GEO_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 2010, 2002),
    ('GMB_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 9716, 9653),
    ('GNB_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 7383, 7298),
    ('GUY_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 2588, 2555),
    ('IRQ_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 16363, 16137),
    ('KAZ_2024_MICS7_v01_M', 2024, 'EXTERNAL_TEST', 5931, 5848),
    ('KGZ_2023_MICS6_v01_M', 2023, 'EXTERNAL_TEST', 3012, 2971),
    ('KIR_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 2134, 2118),
    ('LAO_2023_MICS6_v01_M', 2023, 'EXTERNAL_TEST', 9058, 8887),
    ('LSO_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 3136, 3107),
    ('MKD_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 1256, 1242),
    ('MNE_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 779, 772),
    ('MNG_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 5911, 5850),
    ('PSE_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 5652, 5577),
    ('SRB_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 1184, 1177),
    ('STP_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 1812, 1812),
    ('SUR_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 3373, 3344),
    ('SWZ_2021_MICS6_v01_M', 2021, 'EXTERNAL_TEST', 2179, 2155),
    ('TCA_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 272, 270),
    ('TCD_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 21399, 20945),
    ('TGO_2017_MICS6_v01_M', 2017, 'EXTERNAL_TEST', 4909, 4889),
    ('THA_2022_MICS6_v01_M', 2022, 'EXTERNAL_TEST', 9764, 9477),
    ('TKM_2024_MICS7_v01_M', 2024, 'EXTERNAL_TEST', 3267, 3247),
    ('TON_2024_MICS7_v01_M', 2024, 'EXTERNAL_TEST', 1009, 1000),
    ('TUN_2018_MICS6_v01_M', 2018, 'EXTERNAL_TEST', 3296, 3227),
    ('TUV_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 486, 477),
    ('VUT_2023_MICS6_v01_M', 2023, 'EXTERNAL_TEST', 1799, 1667),
    ('WSM_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 2532, 2456),
    ('XKX_2019_MICS6_v01_M', 2019, 'EXTERNAL_TEST', 1222, 1217),
    ('YEM_2022_MICS6_v01_M', 2022, 'EXTERNAL_TEST', 18011, 17602),
]

_DHS_COLUMNS = ["survey", "year", "decision", "usable_haz_n", "reduced_complete_n",
                "full_complete_n"]
_MICS_COLUMNS = ["survey", "year", "decision", "usable_haz_n", "reduced_complete_n"]


def dhs_assignment() -> pd.DataFrame:
    """The 44 DHS surveys, indexed by survey code."""
    return pd.DataFrame(DHS_ROWS, columns=_DHS_COLUMNS).set_index("survey")


def mics_assignment() -> pd.DataFrame:
    """The 74 MICS surveys, indexed by survey folder name."""
    return pd.DataFrame(MICS_ROWS, columns=_MICS_COLUMNS).set_index("survey")
