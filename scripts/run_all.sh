#!/usr/bin/env bash
# =============================================================================
# run_all.sh - run every step of the study in order, resuming where a run stopped.
# Author: Cameron Renteria
#
# Purpose
#   Produce every table and figure behind the README from the two zip files of the
#   data set: the data facts, the image cache, the classical methods, the three trained
#   networks and their scores, the image table, vehicle and maneuver recognition, the
#   self-organizing map, the recognition of maneuvers from whole drives (as stored and
#   after noise removal), and the figures.
#
# Why this exists
#   One command reproduces the published numbers. A step is skipped when its final output
#   already exists, so a run that stopped (an error, a power cut) continues from the first
#   step that did not finish, and a finished result is never overwritten. The final output
#   checked is the last file each step writes (a training saves its best weights as it
#   goes, so its marker is the record written at the end). A step stopped part-way leaves
#   its folder behind, and the script refuses to overwrite it: move that folder aside
#   before resuming.
#
# Inputs
#   $1           which part to run: denoising, recognition, drives,
#                drives_after_noise_removal, or all (default: all).
#                The first three share nothing but the zip files, so on a computer with
#                cores to spare they can run at the same time, one per terminal. Each
#                network training uses four threads, and so does the recognition
#                network: on a four-core computer, one part after the other is faster.
#                The part drives_after_noise_removal needs the trained networks of
#                denoising and the drive table of drives, so it runs after both.
#   ARCADE_DATA  (environment, required) folder holding Truck.zip and Fullsize_car.zip
#   WORK         (environment) folder for every output (default: ./arcade_work)
#   PYTHON       (environment) Python with the dependencies installed (default: python3)
#
# Outputs (all under WORK)
#   cache/    test, validation and training scenes cut from the zip files (about 4 GB)
#   models/   the three trained networks, one folder each
#   table/    measurements and a small picture of every image (about 1 GB)
#   drive_table/  measurements of every image for following a vehicle through its drive
#   drive_table_<method>/  the same after noise removal by <method>
#   results/  the result tables (comma-separated files) and the records of each step
#   figures/  the figures
#   logs/     one log per step; <part>.done when a part ends, <part>.failed if it stops
#
# Side effects
#   Runs at the lowest processor priority (nice), and the lowest disk priority where the
#   system has ionice (Linux), so the computer stays usable while it works.
# =============================================================================
set -euo pipefail

# --- 1. Settings ---------------------------------------------------------------------
PART="${1:-all}"
WORK="${WORK:-$PWD/arcade_work}"
PYTHON="${PYTHON:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # this scripts/ folder
: "${ARCADE_DATA:?set ARCADE_DATA to the folder that holds Truck.zip and Fullsize_car.zip}"
export ARCADE_DATA
# The scripts import the package from the folder above this one, so a source checkout
# runs without installing anything.
export PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK/logs"
rm -f "$WORK/logs/$PART.done" "$WORK/logs/$PART.failed"

# Lowest priority: nice everywhere, and ionice where the system has it.
LOW=(nice -n 19)
if command -v ionice >/dev/null 2>&1; then LOW+=(ionice -c3); fi

# If any step fails, leave a marker that names it (the step's log holds the error).
CURRENT="start"
trap 'echo "$(date "+%F %T")  FAILED at $CURRENT (see $WORK/logs/$CURRENT.log)" | tee "$WORK/logs/$PART.failed"' ERR

# --- 2. One step: skip it if its final output exists, otherwise run it with a log ---------
# Usage: step NAME FINAL_OUTPUT COMMAND...
# Example, first pass on a fresh folder: "step 02_build_cache cache/split.json ..." finds
# no cache/split.json, runs the command and writes logs/02_build_cache.log. On a second
# run the file exists, so the step prints "skip" and the next step starts at once.
step() {
  local name=$1 final=$2
  shift 2
  CURRENT=$name
  if [ -e "$final" ]; then
    echo "$(date '+%F %T')  skip  $name (found $final)"
    return 0
  fi
  echo "$(date '+%F %T')  run   $name"
  "${LOW[@]}" "$@" > "$WORK/logs/$name.log" 2>&1
  echo "$(date '+%F %T')  done  $name"
}

# --- 3. Part one: noise removal --------------------------------------------------------
# The steps that use worker processes get one thread per worker (OMP_NUM_THREADS=1), so
# the workers do not compete for the same cores.
denoising() {
  step 02_build_cache "$WORK/cache/split.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/02_build_cache.py" --out "$WORK/cache"
  step 03_classical_methods "$WORK/results/classical/classical_summary.csv" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/03_classical_methods.py" \
    --cache "$WORK/cache" --out "$WORK/results/classical"
  # Three trainings of the same network, one per kind of training target.
  for mode in supervised noise2noise pulse_split; do
    step "04_train_$mode" "$WORK/models/$mode/record.json" \
      "$PYTHON" "$HERE/04_train_denoiser.py" --cache "$WORK/cache" --mode "$mode" \
      --out "$WORK/models/$mode"
  done
  step 05_score_denoisers "$WORK/results/learned/learned_summary.csv" \
    "$PYTHON" "$HERE/05_score_denoisers.py" --cache "$WORK/cache" \
    --models "$WORK/models/supervised" "$WORK/models/noise2noise" "$WORK/models/pulse_split" \
    --out "$WORK/results/learned"
  step 10_figure_noise_results "$WORK/figures/noise/noise_figures.json" \
    "$PYTHON" "$HERE/10_figure_noise_results.py" --classical "$WORK/results/classical" \
    --learned "$WORK/results/learned" --models "$WORK/models" --cache "$WORK/cache" \
    --out "$WORK/figures/noise"
}

# --- 4. Part two: the data, recognition and the self-organizing map ----------------------
recognition() {
  step 00_data_facts "$WORK/results/data_facts/data_facts.txt" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/00_data_facts.py" --out "$WORK/results/data_facts"
  step 01_first_look "$WORK/figures/first_look/reader_check.png" \
    "$PYTHON" "$HERE/01_first_look.py" --out "$WORK/figures/first_look"
  step 09_figure_pulse_domain "$WORK/figures/pulse_domain.png" \
    "$PYTHON" "$HERE/09_figure_pulse_domain.py" --out "$WORK/figures/pulse_domain.png"
  step 06_build_image_table "$WORK/table/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/06_build_image_table.py" --out "$WORK/table"
  for task in vehicle maneuver; do
    step "07_recognize_$task" "$WORK/results/recognize_$task/record.json" \
      "$PYTHON" "$HERE/07_recognize.py" --table "$WORK/table" --task "$task" \
      --out "$WORK/results/recognize_$task"
  done
  step 08_self_organizing_map "$WORK/results/self_organizing_map/record.json" \
    env OMP_NUM_THREADS=3 "$PYTHON" "$HERE/08_self_organizing_map.py" --table "$WORK/table" \
    --out "$WORK/results/self_organizing_map"
  step 11_figure_recognition "$WORK/figures/recognition.png" \
    "$PYTHON" "$HERE/11_figure_recognition.py" --vehicle "$WORK/results/recognize_vehicle" \
    --maneuver "$WORK/results/recognize_maneuver" --out "$WORK/figures/recognition.png"
  step 12_figure_self_organizing_map "$WORK/figures/self_organizing_map.png" \
    "$PYTHON" "$HERE/12_figure_self_organizing_map.py" \
    --map "$WORK/results/self_organizing_map" --out "$WORK/figures/self_organizing_map.png"
  step 13_figure_overview "$WORK/figures/overview.png" \
    "$PYTHON" "$HERE/13_figure_overview.py" --table "$WORK/table" --out "$WORK/figures/overview.png"
}

# --- 5. Part three: the maneuver from whole drives ---------------------------------------
# Step 07 runs a second time here, on the drive table and without its network: it gives
# the single-image scores on the very measurements the whole-drive test uses, so the two
# differ only in what a model is given (one image, or one drive).
drives() {
  step 14_build_drive_table "$WORK/drive_table/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/14_build_drive_table.py" --out "$WORK/drive_table"
  step 15_recognize_maneuver_from_drives "$WORK/results/maneuver_from_drives/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/15_recognize_maneuver_from_drives.py" \
    --table "$WORK/drive_table" --out "$WORK/results/maneuver_from_drives"
  step 07_single_images_on_drive_table "$WORK/results/maneuver_single_images/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/07_recognize.py" --table "$WORK/drive_table" \
    --task maneuver --skip-network --out "$WORK/results/maneuver_single_images"
  step 16_figure_maneuver_from_drives "$WORK/figures/maneuver_from_drives.png" \
    "$PYTHON" "$HERE/16_figure_maneuver_from_drives.py" \
    --drives "$WORK/results/maneuver_from_drives" \
    --single "$WORK/results/maneuver_single_images" --out "$WORK/figures/maneuver_from_drives.png"
}

# --- 6. Part four: the same test after the noise has been removed from the images -------------
# One pass per method: measure the noisy images again after noise removal (step 17), then
# run the whole-drive test of step 15 on that table.
#   pass 1: wiener                   the local Wiener gain of the classical study
#   pass 2: network_clean_targets    the gain network trained on clean targets
#   pass 3: network_one_recording    the gain network trained from single recordings
# Step 18 then sets the three next to the stored images.
after_noise_removal() {
  local method=$1
  shift
  step "17_remove_noise_$method" "$WORK/drive_table_$method/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/17_remove_noise_then_measure.py" \
    --table "$WORK/drive_table" --out "$WORK/drive_table_$method" "$@"
  step "15_recognize_maneuver_$method" "$WORK/results/maneuver_from_drives_$method/record.json" \
    env OMP_NUM_THREADS=1 "$PYTHON" "$HERE/15_recognize_maneuver_from_drives.py" \
    --table "$WORK/drive_table_$method" --out "$WORK/results/maneuver_from_drives_$method"
}
drives_after_noise_removal() {
  after_noise_removal wiener --method wiener
  after_noise_removal network_clean_targets --method network --model "$WORK/models/supervised"
  after_noise_removal network_one_recording --method network --model "$WORK/models/pulse_split"
  step 18_compare_noise_removal "$WORK/figures/noise_removal_before_measuring.png" \
    "$PYTHON" "$HERE/18_compare_noise_removal.py" \
    --stored "$WORK/drive_table" "$WORK/results/maneuver_from_drives" \
    --variant "$WORK/drive_table_wiener" "$WORK/results/maneuver_from_drives_wiener" \
    --variant "$WORK/drive_table_network_clean_targets" "$WORK/results/maneuver_from_drives_network_clean_targets" \
    --variant "$WORK/drive_table_network_one_recording" "$WORK/results/maneuver_from_drives_network_one_recording" \
    --out "$WORK/results/noise_removal_comparison" \
    --figure "$WORK/figures/noise_removal_before_measuring.png"
}

# --- 7. Run the part asked for ---------------------------------------------------------
case "$PART" in
  denoising) denoising ;;
  recognition) recognition ;;
  drives) drives ;;
  drives_after_noise_removal) drives_after_noise_removal ;;
  all) recognition; drives; denoising; drives_after_noise_removal ;;
  *) echo "unknown part '$PART': use denoising, recognition, drives, drives_after_noise_removal or all" >&2; exit 2 ;;
esac
date '+%F %T' > "$WORK/logs/$PART.done"
echo "$(date '+%F %T')  finished $PART"
