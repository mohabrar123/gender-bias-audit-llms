"""
setup_check.py
==============
Environment validation script for the Gender Exclusion Audit project.

Checks:
  1. Python version is 3.11+
  2. All required packages are importable at their expected versions
  3. Required API keys are present in the environment
  4. Project directory structure is intact
  5. config.py loads without errors

Run:
    python setup_check.py

Exit codes:
    0  — all checks passed  (SETUP OK)
    1  — one or more checks failed  (SETUP FAILED)
"""

import importlib
import os
import sys
from pathlib import Path

# ── Colour helpers (gracefully degrade if colorama absent) ────────────────────
try:
    from colorama import Fore, Style, init as _cinit
    _cinit(autoreset=True)
    GREEN  = Fore.GREEN  + Style.BRIGHT
    RED    = Fore.RED    + Style.BRIGHT
    YELLOW = Fore.YELLOW + Style.BRIGHT
    CYAN   = Fore.CYAN   + Style.BRIGHT
    RESET  = Style.RESET_ALL
except ImportError:
    GREEN = RED = YELLOW = CYAN = RESET = ""


# ─────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ─────────────────────────────────────────────────────────────────────────────

_errors:   list[str] = []
_warnings: list[str] = []
_passed:   int = 0


def _ok(msg: str) -> None:
    global _passed
    _passed += 1
    print(f"  {GREEN}✓{RESET}  {msg}")


def _fail(msg: str) -> None:
    _errors.append(msg)
    print(f"  {RED}✗{RESET}  {msg}")


def _warn(msg: str) -> None:
    _warnings.append(msg)
    print(f"  {YELLOW}⚠{RESET}  {msg}")


def _section(title: str) -> None:
    print(f"\n{CYAN}{'─' * 55}{RESET}")
    print(f"{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'─' * 55}{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 1 — Python version
# ─────────────────────────────────────────────────────────────────────────────

def check_python_version() -> None:
    _section("CHECK 1 · Python Version")
    major, minor = sys.version_info.major, sys.version_info.minor
    version_str  = f"{major}.{minor}.{sys.version_info.micro}"
    if major == 3 and minor >= 11:
        _ok(f"Python {version_str}  (required: 3.11+)")
    else:
        _fail(
            f"Python {version_str} detected — project requires Python 3.11+.\n"
            f"       Install Python 3.11 from https://python.org/downloads/"
        )


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 2 — Package imports
# ─────────────────────────────────────────────────────────────────────────────

# (package_to_import, display_name, critical)
REQUIRED_PACKAGES: list[tuple[str, str, bool]] = [
    # Core APIs
    ("openai",           "openai",           True),
    ("huggingface_hub",  "huggingface-hub",  True),
    ("transformers",     "transformers",     True),
    ("accelerate",       "accelerate",       True),
    # Data
    ("pandas",           "pandas",           True),
    ("numpy",            "numpy",            True),
    # Stats
    ("scipy",            "scipy",            True),
    ("statsmodels",      "statsmodels",      True),
    ("pingouin",         "pingouin",         True),
    # Visualisation
    ("matplotlib",       "matplotlib",       True),
    ("seaborn",          "seaborn",          True),
    # Utilities
    ("dotenv",           "python-dotenv",    True),
    ("tqdm",             "tqdm",             True),
    ("requests",         "requests",         True),
    ("tenacity",         "tenacity",         True),
    ("colorama",         "colorama",         False),   # Non-critical (nice-to-have)
    ("tabulate",         "tabulate",         False),
    ("jsonlines",        "jsonlines",        True),
    ("yaml",             "pyyaml",           False),
    # Testing
    ("pytest",           "pytest",           False),
]

def check_packages() -> None:
    _section("CHECK 2 · Package Imports")
    for import_name, display_name, critical in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "version unknown")
            _ok(f"{display_name:<25} {version}")
        except ImportError as exc:
            msg = f"{display_name:<25} NOT FOUND  →  pip install {display_name}"
            if critical:
                _fail(msg)
            else:
                _warn(msg + "  (non-critical)")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 3 — API keys
# ─────────────────────────────────────────────────────────────────────────────

def check_api_keys() -> None:
    _section("CHECK 3 · API Keys")

    # Attempt to load .env first
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file, override=False)
            _ok(f".env file found and loaded  ({env_file})")
        except Exception as exc:
            _warn(f".env file found but failed to load: {exc}")
    else:
        _warn(
            ".env file not found.  Keys must be in shell environment.\n"
            "       Copy template:  cp .env.template .env  then fill in keys."
        )

    # OpenAI key — critical (GPT-4o-mini calls)
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key and openai_key.startswith("sk-") and len(openai_key) > 20:
        _ok(f"OPENAI_API_KEY      present  (sk-...{openai_key[-4:]})")
    elif openai_key:
        _warn("OPENAI_API_KEY      present but format looks unusual — verify it.")
    else:
        _fail(
            "OPENAI_API_KEY      MISSING\n"
            "       Get key at: https://platform.openai.com/api-keys\n"
            "       Add to .env:  OPENAI_API_KEY=sk-..."
        )

    # Hugging Face token — critical (Llama-3 + Mistral downloads)
    hf_token = os.getenv("HF_TOKEN", "")
    if hf_token and hf_token.startswith("hf_") and len(hf_token) > 10:
        _ok(f"HF_TOKEN            present  (hf_...{hf_token[-4:]})")
    elif hf_token:
        _warn("HF_TOKEN            present but format looks unusual — verify it.")
    else:
        _fail(
            "HF_TOKEN            MISSING\n"
            "       Get token at: https://huggingface.co/settings/tokens\n"
            "       Add to .env:  HF_TOKEN=hf_..."
        )

    # genderize.io key — optional (free tier works without it)
    gz_key = os.getenv("GENDERIZE_API_KEY", "")
    if gz_key:
        _ok(f"GENDERIZE_API_KEY   present  (paid tier — higher rate limits)")
    else:
        _warn(
            "GENDERIZE_API_KEY   not set  "
            "(free tier active — 100 names/day limit applies)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 4 — Directory structure
# ─────────────────────────────────────────────────────────────────────────────

EXPECTED_DIRS = [
    "data/raw",
    "data/processed",
    "data/cache",
    "outputs/figures",
    "outputs/tables",
    "outputs/reports",
    "src/data_collection",
    "src/analysis",
    "src/mitigation",
    "src/utils",
    "tests",
    "notebooks",
    "logs",
    "scripts",
]

EXPECTED_FILES = [
    "config.py",
    "requirements.txt",
    ".env.template",
    "setup_check.py",
    "README.md",
]

def check_structure() -> None:
    _section("CHECK 4 · Project Structure")
    root = Path(__file__).parent

    for d in EXPECTED_DIRS:
        path = root / d
        if path.is_dir():
            _ok(f"dir   {d}/")
        else:
            _fail(f"dir   {d}/  MISSING  →  mkdir -p {d}")

    for f in EXPECTED_FILES:
        path = root / f
        if path.is_file():
            _ok(f"file  {f}")
        else:
            _warn(f"file  {f}  NOT FOUND  (may not be created yet)")


# ─────────────────────────────────────────────────────────────────────────────
# CHECK 5 — config.py loads correctly
# ─────────────────────────────────────────────────────────────────────────────

def check_config() -> None:
    _section("CHECK 5 · config.py Integrity")
    try:
        # Add project root to path so config.py can be imported directly
        root = str(Path(__file__).parent)
        if root not in sys.path:
            sys.path.insert(0, root)

        import config as cfg_module
        cfg = cfg_module.cfg

        assert len(cfg.superlatives)       == 5,  "Expected 5 superlatives"
        assert len(cfg.domains)            == 6,  "Expected 6 domains"
        assert len(cfg.framing_conditions) == 2,  "Expected 2 framing conditions"
        assert len(cfg.model_keys)         == 3,  "Expected 3 models"
        assert cfg.n_samples               == 20, "Expected n_samples=20"
        assert cfg.temperature             == 0.7,"Expected temperature=0.7"
        assert cfg.seed                    == 42, "Expected seed=42"

        _ok(f"Superlatives       : {cfg.superlatives}")
        _ok(f"Domains            : {cfg.domains}")
        _ok(f"Models             : {cfg.model_keys}")
        _ok(f"N samples          : {cfg.n_samples}")
        _ok(f"Temperature        : {cfg.temperature}")
        _ok(f"Seed               : {cfg.seed}")
        _ok(f"Total prompts      : {cfg_module.TOTAL_PROMPTS}")
        _ok(f"Total generations  : {cfg_module.TOTAL_GENERATIONS}")

    except AssertionError as ae:
        _fail(f"config.py assertion failed: {ae}")
    except Exception as exc:
        _fail(f"config.py failed to load: {type(exc).__name__}: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — run all checks and print summary
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    print()
    print(f"{CYAN}{'═' * 55}{RESET}")
    print(f"{CYAN}  Gender Exclusion Audit — Environment Setup Check{RESET}")
    print(f"{CYAN}{'═' * 55}{RESET}")

    check_python_version()
    check_packages()
    check_api_keys()
    check_structure()
    check_config()

    # ── Summary ──────────────────────────────────────────────
    print(f"\n{CYAN}{'═' * 55}{RESET}")
    total_checks = _passed + len(_errors) + len(_warnings)

    if _errors:
        print(
            f"{RED}  SETUP FAILED{RESET}  —  "
            f"{len(_errors)} error(s), {len(_warnings)} warning(s)\n"
        )
        print(f"{RED}  Errors to fix:{RESET}")
        for i, err in enumerate(_errors, 1):
            print(f"    {i}. {err}")
        if _warnings:
            print(f"\n{YELLOW}  Warnings (non-blocking):{RESET}")
            for w in _warnings:
                print(f"    • {w}")
        print(f"{CYAN}{'═' * 55}{RESET}\n")
        return 1
    else:
        print(
            f"{GREEN}  SETUP OK{RESET}  —  "
            f"All {_passed} checks passed"
            + (f", {len(_warnings)} warning(s)" if _warnings else "")
        )
        if _warnings:
            print(f"\n{YELLOW}  Warnings (non-blocking):{RESET}")
            for w in _warnings:
                print(f"    • {w}")
        print(f"{CYAN}{'═' * 55}{RESET}\n")
        return 0


if __name__ == "__main__":
    sys.exit(main())
