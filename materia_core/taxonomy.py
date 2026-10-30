"""The 26 SASB General Issue Categories, in the project's canonical order.

This order is load-bearing: it is the order of the model's 26 output heads, the
order of the columns in the shipped SICS x SASB matrix, and therefore the order of
the score_* and material_* columns in the output file. Do not reorder it.

It matches the CODES list of the training pipeline (specialize_model.py) exactly.
"""

CODES = [
    "GHG", "AQ", "EM", "WWM", "WHMM", "EI",
    "HR", "CP", "DS", "AA", "PQ", "CW", "SP",
    "LP", "EHS", "EDI",
    "SCM", "MSE", "PICC",
    "BE", "CB", "LRE", "CIRM", "SRM",
    "PDLM", "BMR",
]

# Human-readable names, used only in printed messages and documentation.
NAMES = {
    "GHG": "GHG Emissions",
    "AQ": "Air Quality",
    "EM": "Energy Management",
    "WWM": "Water & Wastewater Management",
    "WHMM": "Waste & Hazardous Materials Management",
    "EI": "Ecological Impacts",
    "HR": "Human Rights & Community Relations",
    "CP": "Customer Privacy",
    "DS": "Data Security",
    "AA": "Access & Affordability",
    "PQ": "Product Quality & Safety",
    "CW": "Customer Welfare",
    "SP": "Selling Practices & Product Labeling",
    "LP": "Labor Practices",
    "EHS": "Employee Health & Safety",
    "EDI": "Employee Engagement, Diversity & Inclusion",
    "SCM": "Supply Chain Management",
    "MSE": "Materials Sourcing & Efficiency",
    "PICC": "Physical Impacts of Climate Change",
    "BE": "Business Ethics",
    "CB": "Competitive Behavior",
    "LRE": "Management of the Legal & Regulatory Environment",
    "CIRM": "Critical Incident Risk Management",
    "SRM": "Systemic Risk Management",
    "PDLM": "Product Design & Lifecycle Management",
    "BMR": "Business Model Resilience",
}

# The five SASB sustainability dimensions -> their categories.
# MaterIA-Large is physically five models, one per dimension; this is that split.
DIMS = {
    "ENV": ["GHG", "AQ", "EM", "WWM", "WHMM", "EI"],
    "SC": ["HR", "CP", "DS", "AA", "PQ", "CW", "SP"],
    "HC": ["LP", "EHS", "EDI"],
    "BMI": ["SCM", "MSE", "PICC", "PDLM", "BMR"],
    "LG": ["BE", "CB", "LRE", "CIRM", "SRM"],
}

DIM_OF = {code: dim for dim, codes in DIMS.items() for code in codes}

SCORE_COLUMNS = [f"score_{c}" for c in CODES]
FLAG_COLUMNS = [f"material_{c}" for c in CODES]

# ---------------------------------------------------------------------------
# The output contract. These columns are ALWAYS present, always in this order,
# whatever the input looked like. Identity columns from the input file are
# passed through in front of them.
# ---------------------------------------------------------------------------
FIXED_OUTPUT_COLUMNS = (
    SCORE_COLUMNS          # 26
    + FLAG_COLUMNS         # 26
    + ["overall_materiality",   # 1
       "materiality_status",    # 1
       "model"]                 # 1
)
assert len(FIXED_OUTPUT_COLUMNS) == 55
