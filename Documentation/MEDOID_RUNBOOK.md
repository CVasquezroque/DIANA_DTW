# Medoid Runbook

This repository provides a single helper CLI to prepare, run, finalize, and inspect full medoid jobs for one `(age, action)` pair:

```bash
python scripts/medoid_job.py --help
```

## Recommended workflow

Use `prepare` in foreground, `run` with `nohup` for long jobs, and `finalize` in foreground.

## Main parameters

- `--age {A,B,C}`
- `--act {1,2,3,4}`
- `--subset_mode {max_label,all}`
- `--medoid_max_time_len 96`
- `--topk 3`
- `--work_root artifacts/medoid_full`
- `--log_root results`
- `--name_suffix some_tag` (optional)

## What each command does

### 1. Prepare

Print the command:

```bash
python scripts/medoid_job.py prepare --age A --act 1 --subset_mode max_label
```

Execute directly:

```bash
python scripts/medoid_job.py prepare --age A --act 1 --subset_mode max_label --execute
```

### 2. Run

Print a `nohup`-ready command:

```bash
python scripts/medoid_job.py run --age A --act 1 --subset_mode max_label --topk 3 --print_nohup
```

Run directly in foreground:

```bash
python scripts/medoid_job.py run --age A --act 1 --subset_mode max_label --topk 3 --execute
```

Typical background execution:

```bash
nohup python scripts/medoid_parts.py run \
  --work_dir artifacts/medoid_full/A1_max_label \
  --topk 3 \
  --overwrite false \
  > results/medoid_full_A1_max_label.log 2>&1 &
```

### 3. Finalize

Print the command:

```bash
python scripts/medoid_job.py finalize --age A --act 1 --subset_mode max_label --topk 3
```

Execute directly:

```bash
python scripts/medoid_job.py finalize --age A --act 1 --subset_mode max_label --topk 3 --execute
```

### 4. Status

```bash
python scripts/medoid_job.py status --age A --act 1 --subset_mode max_label --execute
```

### 5. All

Print the full 3-step workflow:

```bash
python scripts/medoid_job.py all --age A --act 1 --subset_mode max_label --topk 3 --print_nohup
```

Execute all steps sequentially:

```bash
python scripts/medoid_job.py all --age A --act 1 --subset_mode max_label --topk 3 --execute
```

## Naming convention

The helper generates:

- work dir: `artifacts/medoid_full/{AGE}{ACT}_{subset_mode}`
- log file: `results/medoid_full_{AGE}{ACT}_{subset_mode}.log`

Examples:

- `A1_max_label`
- `B3_all`
- `C4_max_label_debug`

## Recommendation

- Use `subset_mode=max_label` when you want only the highest-quality training samples.
- Use `subset_mode=all` when you want the medoid over the full training set.
- Use a different `--name_suffix` if you want to keep multiple runs without overwriting older caches.
