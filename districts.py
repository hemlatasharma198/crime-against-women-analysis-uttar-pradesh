"""The source data spells some districts two ways or uses an earlier name. Map them to one name."""

DISTRICT_ALIASES = {
    "Bhim Nagar": "Sambhal",
    "Chitrakoot Dham": "Chitrakoot",
    "Csm Nagar": "Amethi",
    "J.P.Nagar": "Amroha",
    "Kanshiram Nagar": "Kasganj",
    "Panchshil Nagar": "Hapur",
    "Prabuddh Nagar": "Shamli",
    "Ramabai Nagar": "Kanpur Dehat",
    "St.Ravidasnagar": "Bhadohi",
}


def merge_districts(df):
    out = df.copy()
    out["district"] = out["district"].replace(DISTRICT_ALIASES)
    return out.groupby(["district", "Year"], as_index=False).sum(numeric_only=True)
