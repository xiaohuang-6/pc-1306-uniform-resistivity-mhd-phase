#!/usr/bin/env python3
"""Adversarial tamper suite for PC-1306 (29 distinct tests: guards, manifest, math, physics, 2D tracking, Ohmic/plasmoid audits)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rehash_manifest(work: Path, rel: str) -> None:
    mp = work / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    p = work / rel
    m["files"][rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    mp.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_verify(work: Path, extra_flags: list[str] | None = None, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, "-B"] + (extra_flags or []) + ["verify.py"]
    return subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)


def replace_once(path: Path, old: str, new: str) -> None:
    txt = path.read_text(encoding="utf-8")
    assert txt.count(old) == 1, f"Expected exact 1 occurrence in {path.name}: {old!r} (found {txt.count(old)})"
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")


def copy_repo(dest: Path) -> None:
    shutil.copytree(REPO_DIR, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))


def main() -> None:
    tests: list[tuple[str, str, callable]] = []

    def add(name: str, expected_substr: str, fn: callable) -> None:
        tests.append((name, expected_substr, fn))

    # Guard & manifest tests (1-7)
    add("python_O_refused", "refuses python3 -O", lambda w: None)
    add("pythonoptimize_env_refused", "refuses python3 -O", lambda w: None)
    add("missing_manifest", "Missing manifest file", lambda w: (w / "manifest.json").unlink())
    add("bad_manifest_schema", "Unexpected manifest schema", lambda w: replace_once(w / "manifest.json", '"pc-manifest/1"', '"pc-manifest/99"'))
    add("certs_sha_tamper", "Manifest SHA-256 mismatch for data/certificates.json", lambda w: (w / "data/certificates.json").write_text((w / "data/certificates.json").read_text() + " "))
    add("campaign_sha_tamper", "Manifest SHA-256 mismatch for data/mhd_campaign.csv", lambda w: (w / "data/mhd_campaign.csv").write_text((w / "data/mhd_campaign.csv").read_text() + "\n"))
    add("solver_sha_tamper", "Manifest SHA-256 mismatch for solver/mhd2d.cpp", lambda w: (w / "solver/mhd2d.cpp").write_text((w / "solver/mhd2d.cpp").read_text() + "// tamper\n"))

    # Pure math/symbolic tampering in verify.py (rehashed, 7-15)
    def make_vpy_mut(old: str, new: str):
        def _fn(w: Path) -> None:
            replace_once(w / "verify.py", old, new)
            rehash_manifest(w, "verify.py")
        return _fn

    add("lsc07_eq19_coeff_bad", "AssertionError", make_vpy_mut("abs(float(eq19_coeff) - 1.62802998244417) < 1e-11", "abs(float(eq19_coeff) - 1.50) < 1e-11"))
    add("cb16_pm_exp_bad", "AssertionError", make_vpy_mut("sp.Rational(-1, 4)) == 0", "sp.Rational(1, 4)) == 0"))
    add("jd11_eq28_ratio_bad", "AssertionError", make_vpy_mut("assert ratio_28_at_half == 4", "assert ratio_28_at_half == 1"))
    add("jd11_eq30_ratio_bad", "AssertionError", make_vpy_mut("assert ratio_30_at_half == 2", "assert ratio_30_at_half == 1"))
    add("hesse_max_bad", "AssertionError", make_vpy_mut("assert R_hesse_max == sp.Rational(1, 2)", "assert R_hesse_max == sp.Rational(2, 5)"))
    add("liu17_nr_poly_bad", "AssertionError", make_vpy_mut("2 * a_s ** 4 + 9 * a_s ** 2 - 1", "2 * a_s ** 4 + 8 * a_s ** 2 - 1"))
    add("liu17_rel_root_bad", "AssertionError", make_vpy_mut("a_liu_rel_sym = sp.sqrt(sp.sqrt(5) - 2)", "a_liu_rel_sym = sp.sqrt(sp.sqrt(5) - 1)"))
    add("shi26_identity_bad", "AssertionError", make_vpy_mut("2 / (kv_s * ae_s ** 2 * Z_s) * mi_s / (me_s * be_s * S_s)", "2 / (kv_s * ae_s * Z_s) * mi_s / (me_s * be_s * S_s)"))
    add("cb16_symmetry_bad", "AssertionError", make_vpy_mut("[sp.Eq(vx, -vx), sp.Eq(vy, -vy)]", "[sp.Eq(vx, vx), sp.Eq(vy, -vy)]"))

    # Physics & data tampering WITH manifest rehashed (16-21)
    def mut_solver_hall_sign(w: Path) -> None:
        replace_once(w / "solver/mhd2d.cpp", "if (use_hall) rhs.bz[i] += p.di * w.pb2[i];", "if (use_hall) rhs.bz[i] -= p.di * w.pb2[i];")
        rehash_manifest(w, "solver/mhd2d.cpp")

    def mut_solver_whistler_sign(w: Path) -> None:
        replace_once(w / "solver/mhd2d.cpp", "if (p.b0_lin != 0.0 && use_hall) lin_psi += -p.di * p.b0_lin * ikx * s.bz[i];", "if (p.b0_lin != 0.0 && use_hall) lin_psi += p.di * p.b0_lin * ikx * s.bz[i];")
        rehash_manifest(w, "solver/mhd2d.cpp")

    def mut_camp_eb(w: Path) -> None:
        p = w / "data/mhd_campaign.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        rows[0]["max_e_budget_rel_err"] = "0.05"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_campaign.csv")

    def mut_camp_bz_di0(w: Path) -> None:
        p = w / "data/mhd_campaign.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "scan_di0_eta0.01":
                r["bz_max"] = "1e-6"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_campaign.csv")

    def mut_phase_label(w: Path) -> None:
        p = w / "data/phase_diagram_table.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        rows[0]["local_regime"] = "multi_X_local_coll_subD"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/phase_diagram_table.csv")

    def mut_phase_corona_dreicer(w: Path) -> None:
        p = w / "data/phase_diagram_table.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["name"] == "Solar_Corona_JD11":
                r["ER_over_ED_SP"] = "0.5"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/phase_diagram_table.csv")

    def mut_tail_beta_e(w: Path) -> None:
        p = w / "data/phase_diagram_table.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["name"] == "Magnetotail_Substorm_CLS17":
                r["shi_exact_fac_beta_e"] = r["shi_exact_fac_beta_e"].replace("3.", "1.8458", 1) if "3." in r["shi_exact_fac_beta_e"] else "0.0018458"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/phase_diagram_table.csv")

    def mut_hall2d_saddle_kind(w: Path) -> None:
        p = w / "data/mhd_hall_2d_diag.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "feat_e005_di050_128":
                r["kind_max_at_peak"] = "MAX"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_hall_2d_diag.csv")

    def mut_hall2d_ind_rel(w: Path) -> None:
        p = w / "data/mhd_hall_2d_diag.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "res_e010_di040_256":
                r["max_ind_rel_X0"] = "0.05"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_hall_2d_diag.csv")

    def mut_certs_jd11(w: Path) -> None:
        p = w / "data/certificates.json"
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["theorem2"]["jd11_eq29_exact"] = 0.1434375
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rehash_manifest(w, "data/certificates.json")

    def mut_ohm_exceeded(w: Path) -> None:
        p = w / "data/mhd_ohmic_audit.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "eta0.02_di0":
                r["exceeded_t0"] = "True"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_ohmic_audit.csv")

    def mut_ohm_end_coinc(w: Path) -> None:
        p = w / "data/mhd_ohmic_audit.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "eta0.02_di0.50":
                r["e_ohm_end"] = "0.0375"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_ohmic_audit.csv")

    def mut_plas_clean_xpts(w: Path) -> None:
        p = w / "data/mhd_plasmoid_controls.csv"
        rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
        for r in rows:
            if r["run_tag"] == "S3142_clean":
                r["n_xpts_1d_max"] = "2"
        with p.open("w", newline="", encoding="utf-8") as f:
            dw = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            dw.writeheader()
            dw.writerows(rows)
        rehash_manifest(w, "data/mhd_plasmoid_controls.csv")

    add("solver_hall_sign_flip_rehashed", "AssertionError", mut_solver_hall_sign)
    add("solver_whistler_sign_flip_rehashed", "CalledProcessError", mut_solver_whistler_sign)
    add("campaign_energy_budget_bad_rehashed", "Energy budget residual too large", mut_camp_eb)
    add("campaign_di0_nonzero_bz_rehashed", "AssertionError", mut_camp_bz_di0)
    add("phase_table_wrong_label_rehashed", "AssertionError", mut_phase_label)
    add("phase_table_corona_dreicer_bad_rehashed", "AssertionError", mut_phase_corona_dreicer)
    add("phase_table_tail_beta_e_bad_rehashed", "AssertionError", mut_tail_beta_e)
    add("hall2d_saddle_kind_tamper_rehashed", "AssertionError", mut_hall2d_saddle_kind)
    add("hall2d_ind_rel_tamper_rehashed", "AssertionError", mut_hall2d_ind_rel)
    add("ohm_audit_eta002_exceeded_rehashed", "AssertionError", mut_ohm_exceeded)
    add("ohm_audit_eta002_end_coinc_rehashed", "AssertionError", mut_ohm_end_coinc)
    add("plasmoid_ctrl_clean_xpts_rehashed", "AssertionError", mut_plas_clean_xpts)
    add("certs_jd11_value_bad_rehashed", "AssertionError", mut_certs_jd11)

    rejected = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for idx, (name, expected, fn) in enumerate(tests, 1):
            work = root / f"t_{idx:02d}_{name}"
            copy_repo(work)
            fn(work)
            flags = ["-O"] if name == "python_O_refused" else None
            eenv = {"PYTHONOPTIMIZE": "1"} if name == "pythonoptimize_env_refused" else None
            proc = run_verify(work, extra_flags=flags, extra_env=eenv)
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            ok = (proc.returncode != 0) and (expected in combined)
            if ok:
                rejected += 1
                print(f"[REJECTED {idx:02d}/{len(tests)}] {name} -> rc={proc.returncode} matched={expected!r}", flush=True)
            else:
                print(f"[FAILED   {idx:02d}/{len(tests)}] {name} -> rc={proc.returncode} expected={expected!r}\n{combined[-400:]}", flush=True)
                sys.exit(1)

    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")


if __name__ == "__main__":
    main()
