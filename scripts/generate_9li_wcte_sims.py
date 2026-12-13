import os
import subprocess
from pathlib import Path

WCSIM_EXE = "/scratch/elena/wcsim-install/bin/WCSim"
BASE_MACRO = Path("/scratch/elena/wcsim-install/macros/WCTE.mac")
DAQ_MAC = "/scratch/elena/wcsim-install/macros/daq.mac"

CDS_STL_FILE = "/scratch/elena/WCTE_DATA_ANALYSIS/WCTE-DataAnalysis-PIDcuts/wcte_run/CDS_file/ArmV2.stl"   #no están metidos en la macro, por eso los añado aquí
PMT_POS_FILE_CDS = "/scratch/elena/wcsim-install/data/mPMT_Position_WCTE_CDS.txt"                          # idem

OUT_DIR = Path("/scratch/elena/9Li/sim_9li_fv1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# FV_1: x in [-20, 20] cm, y in [-20, 20] cm, z in [-130, 0] cm
Z_POSITIONS = [-130.0, -125.0, -105.0, -85.0, -65.0, -45.0, -25.0, -5.0, 0.0]
XY_OFFSETS = [(0.0, 0.0), (12.0, 0.0), (-12.0, 0.0), (0.0, 12.0), (0.0, -12.0)]

# Energías alrededor del end-point (~11.9 MeV) y zona del espectro beta de 9Li
ENERGIES_MEV = [6.0, 8.0, 10.0, 11.5, 11.9, 13]
N_EVENTS_PER_RUN = 500
RUN_SIMULATION = False  # Pon True cuando quieras ejecutar WCSim desde Python


def build_macro(
    base_text: str,
    x_cm: float,
    y_cm: float,
    z_cm: float,
    energy_mev: float,
    out_root: Path,
    seed: int,
) -> str:
    geom_pre_construct = [
        "/WCSim/mPMT/PMTtype_inner PMT3inchR14374_WCTE",
        "/WCSim/WCgeom nuPRISMBeamTest_16cShort_mPMT",
        "/WCSim/Geometry/RotateBarrelHalfTower true",
        "/WCSim/PMT/ReplicaPlacement false",
        "/WCSim/PMT/PositionVariation 0 mm",
        "/WCSim/PMT/TankRadiusChange 0 0 0 mm",
        f"/WCSim/Geometry/SetCDSFile {CDS_STL_FILE}",
        f"/WCSim/PMT/PositionFile {PMT_POS_FILE_CDS}",
        "/WCSim/DopingConcentration 0.03",
        "/WCSim/DopedWater true",
    ]

    gps_block = [
        "/mygen/generator gps",
        "/gps/particle e-",
        f"/gps/energy {energy_mev} MeV",
        f"/gps/position {x_cm} {y_cm} {z_cm} cm",
        "/gps/ang/type iso",
    ]

    out_lines = []
    geom_done = False
    gps_done = False
    skip_gen_lines = False
    seed_written = False

    for line in base_text.splitlines():
        s = line.strip()

        # Reemplazar configuración geométrica + CDS + Gd justo antes de /WCSim/Construct
        if s == "/WCSim/Construct":
            if not geom_done:
                out_lines.extend(geom_pre_construct)
                geom_done = True
            out_lines.append("/WCSim/Construct")
            continue

        # Evitar duplicar comandos geométricos que ya van en geom_pre_construct
        if (
            s.startswith("/WCSim/mPMT/PMTtype_inner")
            or s.startswith("/WCSim/WCgeom")
            or s.startswith("/WCSim/Geometry/RotateBarrelHalfTower")
            or s.startswith("/WCSim/PMT/ReplicaPlacement")
            or s.startswith("/WCSim/PMT/PositionVariation")
            or s.startswith("/WCSim/PMT/TankRadiusChange")
            or s.startswith("/WCSim/PMT/PositionFile")
            or s.startswith("/WCSim/Geometry/SetCDSFile")
            or s.startswith("/WCSim/DopingConcentration")
            or s.startswith("/WCSim/DopedWater")
            or s.startswith("/WCSim/BGOPlacement")
            or s.startswith("/WCSim/BGOPosition")
            or s.startswith("/WCSim/SaveCapture")
            or s.startswith("/process/inactivate")
        ):
            continue

        # Dark noise en tank a 0 kHz (como en la macro de AmBe de referencia)
        if s == "/DarkRate/SetDetectorElement tank":
            out_lines.append("/DarkRate/SetDetectorElement tank")
            out_lines.append("/DarkRate/SetDarkRate 0 kHz")
            continue
        if s.startswith("/DarkRate/SetDarkRate"):
            continue

        # Trigger y daq.mac
        if s == "/DAQ/Trigger NoTrigger":
            out_lines.append("#/DAQ/Trigger NoTrigger")
            continue
        if s == "#/DAQ/Trigger NDigits":
            out_lines.append("/DAQ/Trigger NDigits")
            continue
        if s.startswith("/control/execute") and "daq.mac" in s:
            out_lines.append(f"/control/execute {DAQ_MAC}")
            continue

        # Reemplazar generador previo por GPS e- isótropo
        if s.startswith("/mygen/generator"):
            skip_gen_lines = True
            if not gps_done:
                out_lines.extend(gps_block)
                gps_done = True
            continue
        if skip_gen_lines and (s.startswith("/gun/") or s.startswith("/gps/") or s.startswith("/mygen/")):
            continue
        if skip_gen_lines and not (s.startswith("/gun/") or s.startswith("/gps/") or s.startswith("/mygen/")):
            skip_gen_lines = False

        # Salida ROOT, semilla y número de eventos
        if s.startswith("/WCSimIO/RootFile"):
            out_lines.append(f"/WCSimIO/RootFile {out_root}")
            continue
        if s.startswith("/WCSim/random/seed") or s.startswith("#/WCSim/random/seed"):
            if not seed_written:
                out_lines.append(f"/WCSim/random/seed {seed}")
                seed_written = True
            continue
        if s.startswith("/run/beamOn"):
            if not seed_written:
                out_lines.append(f"/WCSim/random/seed {seed}")
                seed_written = True
            out_lines.append(f"/run/beamOn {N_EVENTS_PER_RUN}")
            continue

        out_lines.append(line)

    return "\n".join(out_lines) + "\n"


def main():
    base_text = BASE_MACRO.read_text()
    env = os.environ.copy()
    run_id = 1

    for z in Z_POSITIONS:
        for x, y in XY_OFFSETS:
            for e in ENERGIES_MEV:
                tag = f"x{x:g}_y{y:g}_z{z:g}_E{e:g}".replace("-", "m").replace(".", "p")
                mac_path = OUT_DIR / f"wcte_9li_{tag}.mac"
                root_path = OUT_DIR / f"wcsim_9li_{tag}.root"
                log_path = OUT_DIR / f"wcsim_9li_{tag}.log"

                mac_path.write_text(
                    build_macro(base_text, x, y, z, e, root_path, 30000 + run_id)
                )

                if RUN_SIMULATION:
                    print(f"[{run_id}] Ejecutando pos=({x}, {y}, {z}) cm, E={e} MeV...")
                    with log_path.open("w") as f:
                        subprocess.run(
                            [WCSIM_EXE, str(mac_path)],
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            env=env,
                            check=True,
                        )
                run_id += 1

    print(f"Generados {run_id - 1} macros en {OUT_DIR}")


if __name__ == "__main__":
    main()