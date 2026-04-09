import argparse
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MEDOID_PARTS = ROOT / "scripts" / "medoid_parts.py"


def build_work_dir(args: argparse.Namespace) -> Path:
    suffix = f"_{args.name_suffix}" if args.name_suffix else ""
    return Path(args.work_root) / f"{args.age}{args.act}_{args.subset_mode}{suffix}"


def build_log_path(args: argparse.Namespace) -> Path:
    suffix = f"_{args.name_suffix}" if args.name_suffix else ""
    return Path(args.log_root) / f"medoid_full_{args.age}{args.act}_{args.subset_mode}{suffix}.log"


def quote_cmd(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(p)) for p in parts)


def medoid_parts_cmd(subcmd: str, args: argparse.Namespace) -> list[str]:
    work_dir = build_work_dir(args)
    base = [sys.executable, str(MEDOID_PARTS), subcmd, "--work_dir", str(work_dir)]
    if subcmd == "prepare":
        base.extend(
            [
                "--data_root",
                str(args.data_root),
                "--age",
                str(args.age),
                "--act",
                str(args.act),
                "--subset_mode",
                str(args.subset_mode),
                "--medoid_max_time_len",
                str(args.medoid_max_time_len),
            ]
        )
    elif subcmd == "run":
        base.extend(["--topk", str(args.topk), "--overwrite", str(args.overwrite).lower()])
    elif subcmd == "finalize":
        base.extend(["--topk", str(args.topk)])
    return base


def print_paths(args: argparse.Namespace) -> None:
    print(f"work_dir={build_work_dir(args)}")
    print(f"log_file={build_log_path(args)}")


def print_nolog_cmd(parts: list[str]) -> None:
    print(quote_cmd(parts))


def print_nohup_cmd(parts: list[str], args: argparse.Namespace) -> None:
    log_path = build_log_path(args)
    print(f"nohup {quote_cmd(parts)} > {shlex.quote(str(log_path))} 2>&1 &")


def run_cmd(parts: list[str]) -> int:
    proc = subprocess.run(parts, cwd=str(ROOT))
    return int(proc.returncode)


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--age", type=str, required=True, choices=["A", "B", "C"])
    p.add_argument("--act", type=int, required=True, choices=[1, 2, 3, 4])
    p.add_argument("--subset_mode", type=str, default="max_label", choices=["max_label", "all"])
    p.add_argument("--medoid_max_time_len", type=int, default=96)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--work_root", type=str, default="artifacts/medoid_full")
    p.add_argument("--log_root", type=str, default="results")
    p.add_argument("--name_suffix", type=str, default="")
    p.add_argument("--overwrite", type=str, default="false", choices=["true", "false"])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--print_nohup", action="store_true")


def cmd_prepare(args: argparse.Namespace) -> int:
    parts = medoid_parts_cmd("prepare", args)
    print_paths(args)
    if args.print_nohup:
        print_nohup_cmd(parts, args)
        return 0
    print_nolog_cmd(parts)
    if args.execute:
        return run_cmd(parts)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    parts = medoid_parts_cmd("run", args)
    print_paths(args)
    if args.print_nohup:
        print_nohup_cmd(parts, args)
        return 0
    print_nolog_cmd(parts)
    if args.execute:
        return run_cmd(parts)
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    parts = medoid_parts_cmd("finalize", args)
    print_paths(args)
    if args.print_nohup:
        print_nohup_cmd(parts, args)
        return 0
    print_nolog_cmd(parts)
    if args.execute:
        return run_cmd(parts)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    parts = medoid_parts_cmd("status", args)
    print_paths(args)
    print_nolog_cmd(parts)
    if args.execute:
        return run_cmd(parts)
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    steps = [
        medoid_parts_cmd("prepare", args),
        medoid_parts_cmd("run", args),
        medoid_parts_cmd("finalize", args),
    ]
    print_paths(args)
    if args.print_nohup:
        for step in steps:
            print(quote_cmd(step))
        print()
        print("For long runs, use nohup only on `run`:")
        print_nolog_cmd(steps[0])
        print_nohup_cmd(steps[1], args)
        print_nolog_cmd(steps[2])
        return 0
    for step in steps:
        print_nolog_cmd(step)
        if args.execute:
            code = run_cmd(step)
            if code != 0:
                return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Medoid job helper for age/action runs")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prepare = sub.add_parser("prepare", help="Print or execute prepare for one age/action")
    add_common_args(p_prepare)
    p_prepare.set_defaults(func=cmd_prepare)

    p_run = sub.add_parser("run", help="Print or execute full medoid run for one age/action")
    add_common_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_finalize = sub.add_parser("finalize", help="Print or execute finalize for one age/action")
    add_common_args(p_finalize)
    p_finalize.set_defaults(func=cmd_finalize)

    p_status = sub.add_parser("status", help="Print or execute status for one age/action")
    add_common_args(p_status)
    p_status.set_defaults(func=cmd_status)

    p_all = sub.add_parser("all", help="Print or execute prepare + run + finalize")
    add_common_args(p_all)
    p_all.set_defaults(func=cmd_all)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
