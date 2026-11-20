#!/usr/bin/env python3
import argparse
import re
import subprocess
from pathlib import Path


def run(command):
    subprocess.run(command, check=True)


def compiler_accepts(common: list[str], option: str, build_dir: Path) -> bool:
    probe_source = build_dir / "compiler_option_probe.cpp"
    probe_asm = build_dir / "compiler_option_probe.s"
    probe_source.write_text("int main() { return 0; }\n")
    return subprocess.run(
        [*common, "-S", option, str(probe_source), "-o", str(probe_asm)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def function_body(assembly: str, name: str) -> str:
    # GCC 16 quotes public symbol names in ELF assembly.
    start = re.search(rf'^(?P<quote>"?)(?P<label>_?{re.escape(name)})(?P=quote):[^\r\n]*$',
                      assembly, re.MULTILINE)
    if start is None:
        raise AssertionError(f"missing function label: {name}")
    quote = start["quote"]
    label = re.escape(start["label"])
    tail = assembly[start.end():]
    end_positions = []
    for pattern in [
        rf"^\s*\.size\s+{quote}{label}{quote}\s*,",
        r"^\s*#+\s*-- End function\b",
        # GCC on Mach-O can put a separate cold exception handler before the
        # shared LFE marker. It is not part of the named entry's hot kernel.
        rf"^{quote}{label}\.cold(?:\.[0-9]+)?{quote}:",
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


def loop_bodies(body: str) -> str:
    """Collect loops closed by a backward branch in the x86 assembly fixture."""
    loops = []
    for jump in re.finditer(r"^\s*j[a-z]+\s+([.\w$]+)\b", body, re.MULTILINE):
        label = re.search(rf"^{re.escape(jump[1])}:", body[:jump.start()], re.MULTILINE)
        if label:
            loops.append(body[label.start():jump.end()])
    return "\n".join(loops) or body


def count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text, re.IGNORECASE))


def count_fma(text: str) -> int:
    return count(r"\bvfmadd\w*(?:sd|pd)\b", text)


def double_fma_lanes(body: str) -> int:
    lanes = {"xmm": 2, "ymm": 4, "zmm": 8}
    total = 0
    for line in body.splitlines():
        instruction = line.split("#", 1)[0].split("//", 1)[0]
        fma = re.match(r"\s*vfmadd(?:132|213|231)?(sd|pd)\s+(.*)", instruction)
        if fma:
            if fma[1] == "sd":
                total += 1
            else:
                register = re.search(r"\b([xyz]mm)\d+\b", fma[2])
                if register:
                    total += lanes[register[1]]
    return total


def instruction_mnemonics(text: str) -> list[str]:
    mnemonics = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].split("//", 1)[0].strip()
        if not line or line.startswith(".") or line.endswith(":"):
            continue
        match = re.match(r"([A-Za-z][A-Za-z0-9_.]*)\b", line)
        if match is not None:
            mnemonics.append(match.group(1).lower())
    return mnemonics


def check_function_body_parser():
    # Scalar and packed instructions in both Intel and AT&T syntax.
    probe = ("vfmadd213sd xmm0, xmm1, xmm2 # ymm0\n"
             "vfmadd231pd %xmm3, %xmm4, %xmm5\n"
             "vfmadd132pd ymm6, ymm7, ymm8\n"
             "vfmadd213pd %zmm1, %zmm2, %zmm3\n"
             "# vfmadd213pd ymm9, ymm10, ymm11")
    assert double_fma_lanes(probe) == 1 + 2 + 4 + 8

    loop = loop_bodies(".L1:\n call hot_helper\n jne .L1\n ret\n call cold_handler\n")
    require(r"\bcall hot_helper\b", loop, "a call in the loop must remain visible")
    reject(r"\bcall cold_handler\b", loop, "exception cleanup follows the loop")

    for end in ['.size "probe", .-"probe"', '"probe.cold":', '"probe.cold.1":']:
        body = function_body(f'"probe":\n ret\n{end}\n call cold_handler\nLFE1:\n', "probe")
        assert body.strip() == "ret"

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
        "-DPOLYGNITION_TARGET_PROFILE=0",
        "-I",
        args.include,
    ]

    sources = [args.source]
    if args.bridge_target is not None:
        sources.append(args.bridge_target)

    run([*common, *sources, "-o", str(exe_path)])
    run([str(exe_path)])
    asm_command = [*common, "-S"]
    if compiler_accepts(common, "-masm=intel", build_dir):
        asm_command.append("-masm=intel")
    run([*asm_command, args.source, "-o", str(asm_path)])

    assembly = asm_path.read_text()
    composed = function_body(assembly, "polygnition_codegen_composed_chebyshev")
    literal = function_body(assembly, "polygnition_codegen_literal_chebyshev")
    reject(r"\b(call|j[a-z]+)\b", composed,
           "compile-time composition should leave only straight-line evaluation")
    if instruction_mnemonics(composed) != instruction_mnemonics(literal):
        raise AssertionError("composition no longer matches literal instruction shape")
    static_motzkin = function_body(assembly, "polygnition_codegen_static_motzkin")
    algebra_static_motzkin = function_body(
        assembly, "polygnition_codegen_algebra_static_motzkin")
    runtime_motzkin = function_body(assembly, "polygnition_codegen_runtime_motzkin")
    automatic_degree12 = function_body(assembly, "polygnition_codegen_automatic_degree12")
    automatic_degree20 = function_body(assembly, "polygnition_codegen_automatic_degree20")
    bound_degree20 = function_body(assembly, "polygnition_codegen_bound_degree20")
    automatic_degree48 = function_body(assembly, "polygnition_codegen_automatic_degree48")
    complex_coeff_real_horner = function_body(
        assembly, "polygnition_codegen_complex_coeff_real_horner")
    complex_fma = function_body(
        assembly, "polygnition_codegen_complex_fma")
    static_bridge_degree20 = function_body(
        assembly, "polygnition_codegen_static_bridge_degree20")
    dorn2_degree20 = function_body(assembly, "polygnition_codegen_dorn2_degree20")
    dorn6_degree48 = function_body(assembly, "polygnition_codegen_dorn6_degree48")
    estrin_degree20 = function_body(assembly, "polygnition_codegen_estrin_degree20")
    knuth_eve_degree5 = function_body(
        assembly, "polygnition_codegen_knuth_eve_degree5")
    batch_knuth_eve_degree5 = function_body(
        assembly, "polygnition_codegen_batch_knuth_eve_degree5")
    batch_automatic_degree20 = function_body(
        assembly, "polygnition_codegen_batch_automatic_degree20")
    batch_prepared_throughput_degree20 = function_body(
        assembly, "polygnition_codegen_batch_prepared_throughput_degree20")
    batch_bound_degree20 = function_body(
        assembly, "polygnition_codegen_batch_bound_degree20")
    batch_automatic_float_degree20 = function_body(
        assembly, "polygnition_codegen_batch_automatic_float_degree20")
    batch_preprocessed_motzkin = function_body(
        assembly, "polygnition_codegen_batch_preprocessed_motzkin")
    batch_knuth_complex_aos_degree12 = function_body(
        assembly, "polygnition_codegen_batch_knuth_complex_aos_degree12")
    batch_knuth_split_degree12 = function_body(
        assembly, "polygnition_codegen_batch_knuth_split_degree12")
    batch_horner_split_degree12 = function_body(
        assembly, "polygnition_codegen_batch_horner_split_degree12")

    reject(r"\b(v?divs[sd]|divs[sd]|call)\b", static_motzkin,
           "static Motzkin coefficients regressed to runtime preprocessing")
    reject(r"\b(v?divs[sd]|divs[sd]|call|j[a-z]+)\b", algebra_static_motzkin,
           "algebra-built static Motzkin regressed to runtime work")
    if instruction_mnemonics(algebra_static_motzkin) != instruction_mnemonics(static_motzkin):
        raise AssertionError(
            "algebra-built static quartic no longer matches direct literal instruction shape")
    require(r"\bv?divsd\b", runtime_motzkin,
            "runtime Motzkin preprocessing should still contain the coefficient division")
    if count(r"\bvmulsd\b", automatic_degree12) > 2:
        raise AssertionError(
            "automatic low-degree real evaluation should stay scalar Horner, not Dorn")
    reject(r"\b(call|j[a-z]+)\b", automatic_degree12,
           "automatic low-degree Horner evaluation should be straight-line code")
    if count(r"\bvmulsd\b", automatic_degree20) < 3:
        raise AssertionError(
            "automatic high-degree real evaluation did not materialize Dorn powers")
    if count_fma(automatic_degree20) < 8:
        raise AssertionError(
            "automatic high-degree real evaluation did not lower to Dorn FMA chains")
    reject(r"\b(call|j[a-z]+)\b", automatic_degree20,
           "automatic high-degree Dorn evaluation should be straight-line code")
    if (instruction_mnemonics(bound_degree20) !=
            instruction_mnemonics(automatic_degree20)):
        raise AssertionError(
            "bound point evaluation no longer matches direct evaluation")
    if count_fma(complex_coeff_real_horner) < 6:
        raise AssertionError(
            "complex-coefficient Horner at a real point should lower to scalar FMA chains")
    reject(r"\b(v?mulsd|vfnmadd\w*sd|call|j[a-z]+)\b",
           complex_coeff_real_horner,
           "complex-coefficient Horner should multiply by the real operand, not a lifted complex zero")
    if count(r"\bvfn?madd\w*sd\b", complex_fma) < 4:
        raise AssertionError(
            "all-complex fma should lower to four scalar component FMAs")
    reject(r"\bcall\b", complex_fma,
           "all-complex fma should inline its scalar component algebra")
    reject(r"\bsub\s+rsp\b|\brep\s+movs\w*\b|\bmemcpy\b|\bv?mov\w*\s+(?:xmmword|ymmword|qword|dword)?\s*ptr\s*\[(?:rsp|rbp)",
           static_bridge_degree20,
           "passing a static literal by value should not materialize coefficient storage")
    # Five residue chains span 49 coefficients: 44 steps, one of which
    # simplifies to an addition because the leading coefficient is one.
    if (count_fma(automatic_degree48) < 9 or
            double_fma_lanes(automatic_degree48) < 43 or
            count(r"\bvmul(?:sd|pd)\b", automatic_degree48) < 3):
        raise AssertionError(
            "automatic higher-degree real evaluation did not lower to Dorn FMA chains")
    reject(r"\b(call|j[a-z]+)\b", automatic_degree48,
           "automatic higher-degree Dorn evaluation should be straight-line code")
    for body, name in [(dorn2_degree20, "dorn<2>"), (dorn6_degree48, "dorn<6>")]:
        if count_fma(body) < 8:
            raise AssertionError(f"explicit {name} evaluation did not lower to FMA chains")
        reject(r"\b(call|j[a-z]+)\b", body,
               f"explicit {name} evaluation should be straight-line code")
    if count_fma(estrin_degree20) < 6:
        raise AssertionError("explicit Estrin evaluation did not lower to FMA chains")
    reject(r"\b(call|j[a-z]+)\b", estrin_degree20,
           "explicit Estrin evaluation should be straight-line code")
    if count_fma(knuth_eve_degree5) < 3:
        raise AssertionError(
            "preprocessed Knuth-Eve evaluation did not lower to FMA chains")
    reject(r"\b(v?divs[sd]|divs[sd]|call|j[a-z]+)\b", knuth_eve_degree5,
           "preprocessed Knuth-Eve evaluation should be straight-line code without runtime preprocessing")
    require(r"\bvfmadd\w*pd\b.*[xyz]mm", batch_knuth_eve_degree5,
            "preprocessed Knuth-Eve batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_knuth_eve_degree5),
           "preprocessed Knuth-Eve batch evaluation should inline the vectorized loop body")
    require(r"\bvfmadd\w*pd\b.*[xyz]mm", batch_automatic_degree20,
            "automatic batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_automatic_degree20),
           "automatic batch evaluation should inline the vectorized loop body")
    if (instruction_mnemonics(batch_prepared_throughput_degree20) !=
            instruction_mnemonics(batch_automatic_degree20)):
        raise AssertionError(
            "throughput-prepared batch no longer matches direct tuned batch instruction shape")
    reject(r"\bcall\b", loop_bodies(batch_prepared_throughput_degree20),
           "throughput-prepared batch should inline its retained execution plan")
    if (instruction_mnemonics(batch_bound_degree20) !=
            instruction_mnemonics(batch_automatic_degree20)):
        raise AssertionError(
            "bound batch evaluation no longer matches direct evaluation")
    require(r"\bvfmadd\w*ps\b.*[xyz]mm", batch_automatic_float_degree20,
            "automatic float batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_automatic_float_degree20),
           "automatic float batch evaluation should inline the vectorized loop body")
    require(r"\bvfmadd\w*pd\b.*[xyz]mm", batch_preprocessed_motzkin,
            "preprocessed Motzkin batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_preprocessed_motzkin),
           "preprocessed Motzkin batch evaluation should inline the vectorized loop body")
    require(r"\bvfmadd\w*pd\b.*[yz]mm", batch_knuth_complex_aos_degree12,
            "complex AoS Knuth batch scalar fallback should remain auto-vectorizable")
    require(r"\bvmovupd\b.*[yz]mm", batch_knuth_complex_aos_degree12,
            "complex AoS Knuth batch should use packed AoS loads/stores, not scalar moves only")
    reject(r"\bcall\b", loop_bodies(batch_knuth_complex_aos_degree12),
           "complex AoS Knuth batch evaluation should inline the auto-vectorized loop body")
    require(r"\bvfmadd\w*pd\b.*[xyz]mm", batch_knuth_split_degree12,
            "split real/imag Knuth batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_knuth_split_degree12),
           "split real/imag Knuth batch evaluation should inline the vectorized loop body")
    require(r"\bvfmadd\w*pd\b.*[xyz]mm", batch_horner_split_degree12,
            "split real/imag Horner batch evaluation should lower to packed FMA instructions")
    reject(r"\bcall\b", loop_bodies(batch_horner_split_degree12),
           "split real/imag Horner batch evaluation should inline the vectorized loop body")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxx", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--bridge-target")
    parser.add_argument("--include", required=True)
    parser.add_argument("--build-dir", required=True)
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    check(args, build_dir)


if __name__ == "__main__":
    main()
