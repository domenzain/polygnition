#!/usr/bin/env python3
import argparse
import re
import subprocess
from pathlib import Path


def run(command):
    subprocess.run(command, check=True)


def function_body(assembly: str, name: str) -> str:
    labels = [name, f"_{name}"]
    label_pattern = "|".join(re.escape(label) for label in labels)
    start = re.search(rf"^({label_pattern}):[^\r\n]*$",
                      assembly, re.MULTILINE)
    if start is None:
        raise AssertionError(f"missing function label: {name}")
    label = start.group(1)
    tail = assembly[start.end():]
    end_positions = []
    for pattern in [
        rf"^\s*\.size\s+{re.escape(label)}\b",
        r"^\s*#+\s*-- End function\b",
        # GCC on Mach-O can put a separate cold exception handler before the
        # shared LFE marker. It is not part of the named entry's hot kernel.
        rf"^{re.escape(label)}\.cold(?:\.[0-9]+)?:",
        r"^LFE[0-9]+:",
    ]:
        end = re.search(pattern, tail, re.MULTILINE)
        if end is not None:
            end_positions.append(end.start())
    if not end_positions:
        raise AssertionError(f"missing function end marker: {name}")
    return tail[:min(end_positions)]


def require(pattern: str, text: str, message: str):
    if re.search(pattern, text, re.IGNORECASE) is None:
        raise AssertionError(message)


def reject(pattern: str, text: str, message: str):
    if re.search(pattern, text, re.IGNORECASE) is not None:
        raise AssertionError(message)


def check_function_body_parser():
    for label in ["probe", "_probe"]:
        for end in [f".size {label}, .-{label}", "# -- End function",
                    "LFE1:", f"{label}.cold:\n call cold_handler\nLFE1:",
                    f"{label}.cold.1:\n call cold_handler\nLFE1:"]:
            body = function_body(
                f"{label}:\n call hot_helper\n ret\n{end}\n", "probe")
            require(r"\bcall hot_helper\b", body,
                    "the parser must retain the first instruction")
            reject(r"\bcall cold_handler\b", body,
                   "a separate cold handler is outside the hot kernel")


def check(args, build_dir: Path):
    check_function_body_parser()
    asm_path = build_dir / "codegen_contract.s"
    exe_path = build_dir / "codegen_contract"
    common = [
        args.cxx,
        "-std=c++23",
        "-O3",
        "-march=native",
        "-I",
        args.include,
    ]

    run([*common, args.source, "-o", str(exe_path)])
    run([str(exe_path)])
    asm_command = [*common, "-S"]
    run([*asm_command, args.source, "-o", str(asm_path)])

    assembly = asm_path.read_text()
    automatic_degree12 = function_body(assembly, "polygnition_codegen_automatic_degree12")

    reject(r"\b(call|j[a-z]+)\b", automatic_degree12,
           "automatic low-degree Horner evaluation should be straight-line code")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--include", required=True)
    parser.add_argument("--build-dir", required=True)
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    check(args, build_dir)


if __name__ == "__main__":
    main()
