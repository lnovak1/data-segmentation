# Crash recovery and backups (2026-11-02)

`train.py` could resume after a stop, but that had only been tested with simulated interruptions on tiny data,
and it did not protect against a power cut or a lost disk. The planned sweep is many runs of about 3 hours each,
so these became worth fixing. **No training result changed:** the training step is untouched, and the two
finished runs still match the config.

## What was wrong

| Problem | What it could do | Fix |
|---|---|---|
| Checkpoints were never forced onto the disk | A power cut could leave an empty or partial file under the real name, with no older copy | `replace_durably`: data to disk, rename, folder to disk |
| `steps.csv` and `epochs.csv` were never forced onto the disk | A checkpoint could survive while rows it covers did not: a silent gap in the paper's records | `sync_records` before each checkpoint |
| `write_csv` emptied a file before rewriting it, and a resume does that to `steps.csv` | A crash at that moment could lose the whole log | Write a new file, then `replace_durably` |
| `write_json` did the same to `DONE.json` and `env.json` | An empty `DONE.json` would still mark a run as finished | The same |
| A last row cut short was read as a real row | The resume crashed, or a row with blank columns stayed in the record | `_truncate` drops any row without its final column |
| A damaged checkpoint gave a raw msgpack error | Nothing said what had happened or what to do | A clear error that names the backup to restore |
| Checkpoints and prediction maps were only on D:, and are git-ignored | One failed disk would lose them | Backups to another physical disk |

## The backup

`run.backup_dir` is `/mnt/e/caries-backup`, which is `E:\caries-backup`. The machine has three physical disks, all
reported healthy, so this copy is on a different drive from the runs:

| Drive | Disk | Holds |
|---|---|---|
| D: | Kingston SNV3S 1 TB (SSD) | The project and `runs/` |
| E: | Seagate ST1000DM003 1 TB (HDD) | The backup; 931 GB free |
| C: | Samsung 980 PRO 1 TB (SSD) | WSL's disk, with the prepared data the runs read |

- **What is copied.** After every epoch, whatever changed in the run folder, then everything once more at the
  end, including the prediction maps. The time is not counted in `epoch_seconds`. E: wrote about 110 MB/s when
  measured, so a checkpoint of 275 MB should cost 2 to 3 seconds in an epoch of about 250.
- **Order.** Records, then `checkpoint_last/`, then `checkpoint_best/`, each file whole, the same order as the
  run itself. If a copy stops anywhere, the backup is still a folder a run can resume from.
- **The two finished runs** were copied on 2026-11-02: 1,087 and 1,086 files, 893 MB. Their checkpoints and JSON
  files were compared by SHA-256 with the originals and match.
- **A run refuses to start without the folder**, and the code never creates it. If the disk were gone, `/mnt/e`
  could remain as an empty folder, and creating the backup there would quietly put it on C:. If it goes missing
  mid-run, the run prints a warning and carries on, because stopping would lose more than the backup protects.

To recover from a lost disk, set `run.runs_dir` to the backup folder and run the same command. If only a
checkpoint is damaged, the error names the backup; replace the whole run folder with it, so that its records and
checkpoints stay in step.

## The drill

`tools/recovery_drill.py` repeated the Celo2 run at lr 1e-4 and seed 0 with the real data and GPU, using the
finished run as the reference, which was never interrupted. It sent SIGKILL in the middle of epoch 2 and restarted
the run; sent SIGKILL in the middle of epoch 3, deleted the run folder as if its disk had died, and restarted from
the backup on E:; then stopped after epoch 3. The result is in `results/recovery_drill.json`:

| Check | Result |
|---|---|
| Resumed at epoch 2 on the same disk | Yes |
| Resumed at epoch 3 from the backup | Yes |
| Rows of `steps.csv` compared | 933, of which 0 differ |
| Rows of `epochs.csv` compared | 3, of which 0 differ |

The comparison is exact, with no tolerance, on every column except timing: learning rate, loss, gradient norm,
update norm, and every validation score. This also shows that a run on this GPU repeats exactly from one process
to the next, even with code changed since the original run.

## How the tests were checked

New tests run a real process that kills itself with SIGKILL, in the middle of an epoch and in the middle of a
save, then resume it and require a byte-identical checkpoint. Those two passed before any fix, which was the first
real evidence that the existing resume logic survives a process dying. Others cover torn rows, the order of the
disk calls, damaged checkpoints, and each backup rule.

`analysis/mutation_check.py recovery` then broke a copy of the code in 23 ways, such as removing each `fsync`,
rewriting a CSV in place, keeping torn rows, reversing the backup order, and recreating a missing backup folder.
The tests passed on the unbroken copy first, and all 23 breaks were caught.

## What is still not proven

- **A real power cut.** SIGKILL ends the process but not the operating system, so data it holds still reaches
  the disk. The order of the calls is tested, and `fsync` runs without error on D: and E: under WSL, but nobody
  has cut the power. On this machine `fsync` passes from WSL through Windows to the drive, and a drive with a
  volatile cache could still lose data it has reported as written.
- **A real hardware fault.** The drill shows what happens when the process dies. A GPU driver reset or a machine
  that hangs was not produced.
- **Anything that hits the whole computer.** Both copies are in one machine, so a surge, fire or theft could take
  both. GitHub holds the CSV and JSON records once pushed, but no off-site copy of the checkpoints exists.
- **Silent damage.** A checkpoint with flipped bits that still parses is not detected. Only damage that breaks
  the file is.
- **Coverage.** The drill ran on Celo2, the harder optimizer state, for 3 of 40 epochs. AdamW was not drilled.

Also left as it is: if a crash lands between the row in `results/index.csv` and `DONE.json`, a rerun adds that
row a second time. The window is a fraction of a second, the duplicate is visible, and writing them in the other
order would risk losing the row.
