# Result tables

The small text outputs of the final run of [scripts/run_all.sh](../scripts/run_all.sh), copied here unchanged; the largest tables are compressed with gzip (`.csv.gz`), which pandas reads directly. They are the evidence behind every number in [docs/RESULTS.md](../docs/RESULTS.md) and the README. The large binary outputs (the image cache, the network weights, the compact pictures of every image and the weights of the map) are not kept: rerunning the script makes them again. The columns of each table are described in the docstring of the script that wrote it.

| Path | Written by | Contents |
|:--|:--|:--|
| `data_facts/data_facts.txt`, `data_facts.json` | `00_data_facts.py` | What the published files contain, measured on 80 sampled scenes: noise floors, axes, tapers, the shared target signal (the basis of [docs/DATA.md](../docs/DATA.md)) |
| `split.json` | `02_build_cache.py` | The scenes of the training, validation and test parts, and the settings of the split |
| `classical/classical_per_image.csv` | `03_classical_methods.py` | Every classical method on every test scene at every noise level |
| `classical/classical_summary.csv` | `03_classical_methods.py` | Mean and standard deviation per method and noise level |
| `classical/classical_tuning.json` | `03_classical_methods.py` | The settings tried on the validation scenes and the ones chosen |
| `models/<training>/training.csv` | `04_train_denoiser.py` | Learning rate, training loss and validation loss through training, for each of the three networks |
| `models/<training>/record.json` | `04_train_denoiser.py` | Every setting, the best iteration and the software versions of each training |
| `learned/learned_per_image.csv`, `learned_summary.csv` | `05_score_denoisers.py` | The three networks on the same test scenes, with the same scores as the classical methods |
| `table/images.csv.gz`, `record.json` | `06_build_image_table.py` | Labels, noise floor, peak and the 42 measurements of every one of the 11,984 images |
| `recognize_vehicle/` | `07_recognize.py` | Accuracy per protocol, model and condition (`accuracy.csv`), every test prediction (`predictions.csv.gz`), settings and counts (`record.json`) |
| `recognize_maneuver/` | `07_recognize.py` | The same for maneuvers, plus the accuracy of the majority vote over each drive (`drives.csv`) |
| `self_organizing_map/map_nodes.csv`, `record.json` | `08_self_organizing_map.py` | The node of every image on the map; the settings, the errors of the map and the purity of its nodes for each label |
| `drive_table/images.csv.gz`, `record.json` | `14_build_drive_table.py` | Labels, noise floor, peak, cut and the 42 measurements of every image, taken on locally averaged power so that the weak car can be followed through its drive |
| `maneuver_from_drives/` | `15_recognize_maneuver_from_drives.py` | Maneuver recognition from whole drives: the time courses (`courses.csv`), every answer (`predictions.csv.gz`), accuracy with its range (`accuracy.csv`), confusions (`confusion.csv`), every shuffled-label test (`shuffled.csv`), accuracy against the seconds observed (`observed_time.csv`), settings and the summary of the shuffled-label tests (`record.json`) |
| `maneuver_single_images/` | `07_recognize.py` | Maneuver recognition from single images with the classical models on the drive table: what the whole-drive scores are compared with |
| `drive_table_wiener/`, `drive_table_network_clean_targets/`, `drive_table_network_one_recording/` | `17_remove_noise_then_measure.py` | The drive table with the four noise conditions measured after noise removal by the named method (`images.csv.gz`), the size check (`agreement.csv`), the same check per direction (`agreement_by_direction.csv`), the method and its settings (`record.json`) |
| `maneuver_from_drives_wiener/`, `maneuver_from_drives_network_clean_targets/`, `maneuver_from_drives_network_one_recording/` | `15_recognize_maneuver_from_drives.py` | The whole-drive test on each of those tables: the same files as `maneuver_from_drives/` |
| `noise_removal_comparison/` | `18_compare_noise_removal.py` | The methods side by side: pixels kept, share found and size check (`measurement.csv`, and per direction `measurement_by_direction.csv`); maneuver accuracy per vehicle and condition with its difference from the stored images and the range of that difference (`accuracy.csv`); accuracy per held-out direction (`accuracy_by_held_out_direction.csv`) |
| `environment_pip_freeze.txt` | | The exact versions of every Python package used for the run |

The numbers next to the figures (`docs/figures/*.json`) are written by the figure scripts.
