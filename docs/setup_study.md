# Set up an FCC-ee correction study from scratch

This example prepares one clean Z-pole reference and corrects **50 machines**
with error seeds **132645 through 132694**. Each seed has its own `run.py`.
All jobs read the same reference, including the response matrices. You can
check the results with Python and a terminal.

```text
/shared/fccee/
├── references/z_lcc_v1/
│   ├── prepare/                        scripts, source optics and logs
│   ├── reference.json
│   ├── optics/
│   ├── global_responses_5d/
│   ├── ip_responses/
│   └── normal_off_momentum_responses/
└── campaigns/run_001/
    ├── seed_132645/
    │   ├── run.py
    │   ├── run.log
    │   ├── progress.jsonl
    │   ├── correction_quality.json
    │   └── final_machine.json.gz       when ready for tracking
    ├── seed_132646/
    └── …
```

Use Bash on Linux or macOS. You need Git, Python 3.13 with `venv`, a C
compiler, and access to GitHub and PyPI during installation. Choose a writable
filesystem visible to the workers. Allow space for the global responses
(about 13 GB in our Z-pole study), the IP and chromatic matrices, temporary
files and all seed outputs. One completed seed used about 43 MB before logs.

## 1. Install the software

Start in a fresh directory. The checkout contains the input lattice, the
nominal positron machine and 50 clean squeeze settings. You will generate all
the commissioning responses in step 3.

```bash
mkdir -p "$HOME/fccee-study"
cd "$HOME/fccee-study"
git clone --branch dev/vector-targets https://github.com/xsuite/fccee_xsuite_tuning.git
python3.13 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ./fccee_xsuite_tuning
python -m pip check
python -c 'import fccee_tuning as fct; print(fct.__version__, fct.run_commissioning)'
```

The package pins the Xdeps and Xtrack revisions needed for vector targets.
Keep the checkout for the preparation scripts, input files and optional viewer.
For a different source lattice, see [how to regenerate the squeeze optics](../large_beta_optics/README.md).

## 2. Choose the study paths

Edit `STORE` below to point to your shared storage. For a local study you can
use `"$HOME/fccee-data"`. Keep the reference and campaign names separate so a
later campaign can reuse the same reference.

```bash
cat > "$HOME/fccee-study/activate.sh" <<'SH'
source "$HOME/fccee-study/venv/bin/activate"
export REPO="$HOME/fccee-study/fccee_xsuite_tuning"
export STORE="/shared/fccee"
export REF="$STORE/references/z_lcc_v1"
export CAMPAIGN="$STORE/campaigns/run_001"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export XSUITE_ALLOW_KERNEL_COMPILATION=0 XSUITE_CFFI_FORBID_COMPILE=1
SH
source "$HOME/fccee-study/activate.sh"
mkdir -p "$STORE/references" "$STORE/campaigns"
```

Source `"$HOME/fccee-study/activate.sh"` in each new shell or batch job.
Workers need the same software and reference path. If they cannot see your
home directory, provision the same environment on those machines and adapt
the activation path. The scripts below use the installed Python package.

## 3. Generate the reference and responses once

The four preparation scripts currently set `REFERENCE_DIR` inside each file.
The following block copies them to a new reference directory and changes that
one setting in the copies. The checkout stays unchanged. The copy of the input
optics keeps the relative path expected by `100a`.

```bash
(
    set -eu
    mkdir "$REF"
    mkdir -p "$REF/prepare/large_beta_optics"
    cp -R "$REPO/large_beta_optics/optics" "$REF/prepare/large_beta_optics/"
    for src in "$REPO"/100[abcd]_*.py; do
        dest="$REF/prepare/$(basename "$src")"
        sed 's/^REFERENCE_DIR = .*/REFERENCE_DIR = Path(__file__).resolve().parent.parent/' \
            "$src" > "$dest"
        grep -Fxq 'REFERENCE_DIR = Path(__file__).resolve().parent.parent' "$dest"
    done
    git -C "$REPO" rev-parse HEAD > "$REF/prepare/commit.txt"
    python -m pip freeze > "$REF/prepare/packages.txt"
)
```

If `mkdir "$REF"` reports that the directory exists, check whether another
study is using it. Choose a fresh name for a new calibration. Use only one
preparation job per reference.

| Order | Script | What it produces |
| --- | --- | --- |
| 1 | [100a](../100a_prepare_reference.py) | Rematched optics and `reference.json` after checking the reloaded nominal machine |
| 2 | [100b](../100b_prepare_responses.py) | Fixed taper, reference optics, global response matrices and SVDs at 11 β* settings |
| 3 | [100c](../100c_prepare_ip_responses.py) | IP waist and chromatic skew responses, synchronous optics and optics at ±0.3% and ±0.6% momentum offsets |
| 4 | [100d](../100d_prepare_off_momentum_responses.py) | Normal-quadrupole response for chromatic optics |

Run on a compute node with sufficient memory. The last two steps use up to
three response workers each by default. Run the steps in order and stop on
the first error.

```bash
(
    set -eu
    cd "$REF/prepare"
    for script in 100a_prepare_reference.py 100b_prepare_responses.py \
                  100c_prepare_ip_responses.py 100d_prepare_off_momentum_responses.py; do
        echo "Running $script"
        python -u "$script" > "$script.log" 2>&1
    done
    echo "Preparation complete"
)
```

Follow the active log in another shell, for example
`tail -f "$REF/prepare/100b_prepare_responses.py.log"`. If a command fails,
inspect that log before continuing. You can run individual scripts in
`"$REF/prepare"` to retry a failed step and then run its successors.
Keep the code and reference fixed while workers are running.

### Check the prepared data

Run this before submitting any seeds. It uses the same reference loaders as
commissioning, checks the global grid and loads both IP and chromatic responses.
The large global matrices are loaded as needed during correction.

```bash
python - <<'PY'
import os
from pathlib import Path
from fccee_tuning.commissioning.commissioning_settings import (
    commissioning_ip_settings, make_commissioning_settings)
from fccee_tuning.corrections.corr_chromatic_optics import ChromaticOpticsSettings
from fccee_tuning.machine.optics import COMMISSIONING_START, OpticsScan
from fccee_tuning.responses.ip_references import (
    load_ip_references, load_chromatic_optics_references)
from fccee_tuning.responses.response_cache import GLOBAL_RESPONSES, OpticsResponseCache

root = Path(os.environ["REF"])
optics = root / "optics"
grid = OpticsResponseCache(root / GLOBAL_RESPONSES)
grid.load_references(optics / "fccee_z_lcc_nominal.json", COMMISSIONING_START,
                     OpticsScan(optics), make_commissioning_settings())
ip = commissioning_ip_settings()
reference, responses, _ = load_ip_references(root, ip)
load_chromatic_optics_references(root, ChromaticOpticsSettings(), ip, reference)
print(len(grid.references), "global settings,", len(responses), "IP responses, chromatic optics loaded")
PY
```

Expect **11 global settings and 2 IP responses**, plus chromatic optics.
The reference can now be read-only for the seed jobs. A seed change alone
requires no recalibration. If a loader reports a mismatch, check the software
and settings against `prepare/commit.txt` and `prepare/packages.txt`. For a
changed lattice or response definition, follow the
[rebuild rules](../README.md#run-a-seed). Keep the old reference for its
existing campaigns.

## 4. Create one folder and one driver per seed

This generator writes the seed number and absolute reference path into each
`run.py`. Output goes next to that script regardless of the job's working
directory. Creating the campaign fails if its name is already in use.

```bash
python - <<'PY'
import os
from pathlib import Path

campaign = Path(os.environ["CAMPAIGN"])
reference = Path(os.environ["REF"]).resolve(strict=True)
campaign.mkdir()
for seed in range(132645, 132695):
    folder = campaign / f"seed_{seed}"
    folder.mkdir()
    (folder / "run.py").write_text(f'''import logging
from pathlib import Path
import fccee_tuning as fct

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("xdeps").setLevel(logging.WARNING)
config = fct.CommissioningRunConfig(
    seed={seed},
    reference_dir=Path({str(reference)!r}),
    output_dir=Path(__file__).resolve().parent,
)

if __name__ == "__main__":
    state = fct.run_commissioning(config)
    print(state.quality)
''')
PY
```

Each call generates the machine errors from its seed and runs the full
correction. The default measurement-noise seeds are fixed across machines.
See [commissioning settings](../fccee_tuning/commissioning/commissioning_settings.py)
if the study also needs independent noise realizations.

## 5. Run one seed first

Use the first seed to check that the compute node can read the responses,
write results and complete the full sequence. Start with a fresh folder.
Rerunning in place removes the previous final machine and replaces the log.

```bash
first="$CAMPAIGN/seed_132645"
python -u "$first/run.py" > "$first/run.log" 2>&1
cat "$first/correction_quality.json"
```

During the run, open a second terminal, source the activation script and
use `tail -f "$CAMPAIGN/seed_132645/run.log"`.
For the [optional viewer](../README.md#live-progress-viewer),
run `python "$REPO/progress_viewer.py" --file "$CAMPAIGN/seed_132645/progress.jsonl"`
and open the printed URL. The viewer checks process IDs on its own host.
For a remote job, use the scheduler to confirm whether it is still running.

### Read the result without the viewer

Start with `correction_quality.json`. Check the status and file before
interpreting the warning count.

| Question | What to check |
| --- | --- |
| Did correction finish and export a machine? | `status` is `completed`, `tracking_ready` is `true` and `final_machine.json.gz` exists. |
| Did the retained optics cross a warning level? | Inspect `final_warnings`. An empty list means zero final warnings. |
| Did the retained optics miss a target? | Inspect `final_issues`. A small miss can be below the warning level. |
| What happened earlier? | `issues`, `warnings` and `targets_met` describe the correction stages. Inspect `ip_correction/progress.json` and `normal_optics/progress.json` for details. |
| What if the job stopped? | For `failed`, `squeeze_incomplete` or `incomplete`, inspect `error` when present and the end of `run.log`. A killed job can leave `running` or no report. |

For example, a final IP β error of 0.507% misses the 0.5% target and stays
below the 1% warning level. The machine can be ready for tracking with zero
final warnings. Decide whether the study also requires every target to be met.

## 6. Run the remaining 49 seeds

After checking the first result, run the remaining jobs sequentially with
the following loop. It skips folders with an existing report or log and
continues after a failed job.

```bash
for folder in "$CAMPAIGN"/seed_*; do
    if [ -e "$folder/correction_quality.json" ] || [ -e "$folder/run.log" ]; then
        continue
    fi
    echo "Running $folder"
    python -u "$folder/run.py" > "$folder/run.log" 2>&1 || echo "Failed: $folder"
done
```

On a cluster, submit one independent process per remaining folder instead.
Each job sources the environment and runs `python -u /absolute/path/to/seed_N/run.py`.
Send its output to that seed's `run.log`. Start with a few concurrent jobs
and check memory use and shared storage throughput before increasing parallelism.

**Never run two jobs in the same seed folder.** To retry, copy just
`run.py` into a fresh directory and run the copy.

## 7. Review the campaign

This terminal report reads each seed independently, including jobs that have
yet to produce a report. A dash means the final result is unavailable.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

print("seed         status              ready   final misses   final warnings")
for folder in sorted(Path(os.environ["CAMPAIGN"]).glob("seed_*")):
    report = folder / "correction_quality.json"
    q = json.loads(report.read_text()) if report.is_file() else {}
    status = q.get("status", "no report")
    ready = (status == "completed" and q.get("tracking_ready")
             and (folder / "final_machine.json.gz").is_file())
    misses = len(q["final_issues"]) if ready else "-"
    warnings = len(q["final_warnings"]) if ready else "-"
    print(f"{folder.name:12} {status:19} {str(bool(ready)):7} {misses!s:14} {warnings}")
PY
```

For example, a completed seed with one small target miss and a seed still
running would appear as follows.

```text
seed         status              ready   final misses   final warnings
seed_132645  completed           True    1              0
seed_132646  running             False   -              -
```

Use each selected seed's `final_machine.json.gz` for
[transmission studies](../README.md#transmission). Keep its quality report,
driver and reference together with the study records.
