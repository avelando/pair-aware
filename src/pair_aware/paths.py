from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DEVELOPMENT_DIR = DATA_DIR / "development"
EVALUATION_DIR = DATA_DIR / "evaluation"
MANIFEST_DIR = DATA_DIR / "manifests"
AUDIT_DIR = DATA_DIR / "audit"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EXPLORATORY_DIR = ARTIFACTS_DIR / "exploratory"
OFFICIAL_DIR = PROJECT_ROOT / "results" / "official"
SUPPLEMENTARY_DIR = PROJECT_ROOT / "results" / "supplementary"
REPORT_DIR = PROJECT_ROOT / "results" / "report"
