"""One checked conversion pipeline for the desktop and command line."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from catalog import GGML, MODES, NATIVE, ROOT, check, inspect, safefile
from engines import dense


def needs_python(m, key):
    return key not in ("dense", "q4dense") and (
        key not in ("q8_0", "q5_k_m") or m.path.is_dir()
    )


def requirements(m, key, home=ROOT):
    req = []
    if key in ("dense", "q4dense", "tq"):
        req.append(GGML)
    if key in ("q8_0", "q5_k_m"):
        req.append(NATIVE / "llama-quantize.exe")
    if needs_python(m, key):
        req.append(home / "work/runtime/Scripts/python.exe")
        if key in ("mmproj", "q8_0", "q5_k_m"):
            req.append(home / "vendor/llama.cpp/convert_hf_to_gguf.py")
    if key in ("tq", "tqcr"):
        req.append(home / "work/trellis.dll")
    if key == "tq":
        req.extend([home / "work/gyroref.dll", home / "work/prism.json"])
    return [p for p in req if not p.is_file()]


def run(args, log):
    print("Запуск", Path(args[0]).name, flush=True)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONOPTIMIZE", None)
    if getattr(sys, "frozen", False) and os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetDllDirectoryW(None)
    r = subprocess.run(
        list(map(str, args)),
        check=False,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode:
        raise RuntimeError(
            f"{Path(args[0]).name} завершился с кодом {r.returncode}. Подробности в журнале."
        )


def materialize(
    m,
    key,
    dst,
    tmp,
    home,
    threads,
    log,
    profile,
    *,
    keep_f32_embed=False,
    bake_lora=None,
    lora_strength=1.0,
):
    os.environ["SM75_HOME"] = str(home)
    src = m.path
    if key == "q4dense":
        from engines.qwen4_dense import build

        build(src, src.parent / "mixed", dst, GGML)
        return
    py = home / "work/runtime/Scripts/python.exe"
    if key in ("dense", "tq"):
        target = dst if key == "dense" else tmp / "dense.gguf"
        dense.main(
            [
                str(src),
                str(target),
                "--threads",
                str(threads),
                "--lib",
                str(GGML),
                "--profile",
                str(profile if key == "dense" else dense.PROFILE),
            ]
        )
        if key == "dense":
            return
    if key in ("q8_0", "q5_k_m", "mmproj"):
        weights = src
        if src.is_dir():
            weights = tmp / "source.gguf"
            hf = home / "vendor/llama.cpp/convert_hf_to_gguf.py"
            run(
                [py, "-X", "utf8", hf, src, "--outtype", "bf16", "--outfile", weights]
                + (["--mmproj"] if key == "mmproj" else []),
                log,
            )
            if key == "mmproj":
                files = list(tmp.glob("*.gguf"))
                check(len(files) == 1, "Не найден отдельный проектор")
                files[0].rename(dst)
                return
        run([NATIVE / "llama-quantize.exe", weights, dst, key.upper(), threads], log)
    else:
        cmd = [
            py,
            "-X",
            "utf8",
            "-u",
            ROOT / "engines/advanced.py",
            src,
            dst,
            m.arch,
            key,
            int(m.scaled),
            tmp,
        ]
        if keep_f32_embed:
            cmd.append("--keep-f32-embed")
        if bake_lora is not None:
            cmd.extend(["--bake-lora", str(bake_lora), "--lora-strength", str(lora_strength)])
        run(cmd, log)


def validate_output(m, key, dst, home):
    check(key in m.modes, "Этот режим несовместим с моделью")
    check(dst.suffix.lower() == "." + MODES[key].ext, "Неверное расширение результата")
    check(dst.parent.is_dir(), "Выберите существующую папку для результата")
    for f in (dst, dst.with_suffix(".json")):
        check(
            not f.exists() and not f.is_symlink(),
            f"Уже существует {f.name}. Измените имя результата.",
        )
    missing = requirements(m, key, home)
    check(
        not missing,
        "Нужна среда конвертации. См. «Настройки». "
        + ", ".join(p.name for p in missing),
    )
    if key == "q4dense":
        check(
            (m.path.parent / "mixed/bf16.json").is_file(),
            "Нужна папка mixed с исходными BF16. См. README.",
        )
    estimate = m.exact if key in ("dense", "q4dense") else 0
    if key in ("q5_k_m", "q8_0") and m.path.is_dir():
        estimate = int(m.size * 1.35)
    if key in ("tq", "tqcr"):
        estimate = 8 * 1024**3
    if key in ("q5_k_m", "q8_0") and m.path.is_file():
        estimate = int(m.size * 0.36)
    if key == "repack":
        estimate = int(m.size * 0.95)
    if key == "encoder":
        estimate = int(m.size * 0.99)
    if key in ("int8", "w4a4"):
        estimate = int(m.size * (0.45 if key == "int8" else 0.23))
    if estimate:
        check(
            shutil.disk_usage(dst.parent).free >= estimate + 1024**2,
            "Недостаточно места для результата и временных весов.",
        )


def convert(
    source,
    key,
    dst,
    tmp,
    home=ROOT,
    threads=4,
    log=None,
    profile=dense.PROFILE,
    *,
    keep_f32_embed=False,
    bake_lora=None,
    lora_strength=1.0,
):
    start = time.monotonic()
    m = inspect(source)
    validate_output(m, key, dst, home)
    check(1 <= threads <= 32, "Допустимо от 1 до 32 потоков")
    if keep_f32_embed:
        check(
            key == "encoder" and not m.scaled,
            "--keep-f32-embed доступен только для прямых BF16/FP32 энкодеров Qwen3-VL",
        )
    if bake_lora is not None:
        check(
            m.arch in ("krea2", "wan") and key in ("int8", "w4a4"),
            "--bake-lora доступен только для диффузионных моделей Krea 2 / WAN в INT8 или W4A4",
        )
        lora_path = Path(bake_lora)
        check(
            lora_path.is_file() and lora_path.suffix.lower() == ".safetensors",
            "Файл --bake-lora должен быть существующим .safetensors",
        )
    staged = tmp / ("model." + MODES[key].ext)
    report = dst.with_suffix(".json")
    print(m.title, "/", MODES[key].title, flush=True)
    materialize(
        m,
        key,
        staged,
        tmp,
        home,
        threads,
        log,
        profile,
        keep_f32_embed=keep_f32_embed,
        bake_lora=bake_lora,
        lora_strength=lora_strength,
    )
    print("Проверка результата…", flush=True)
    check(staged.is_file() and staged.stat().st_size > 8, "Нет выходного файла")
    if key in ("dense", "q4dense"):
        details = dense.load(staged.with_suffix(".json"))
        details["output"] = dst.name
        if key == "q4dense":
            details["sha256"] = details["overlay_sha256"]
    else:
        if staged.suffix == ".gguf":
            meta, ts = dense.read_gguf(staged, inspect_only=True)
            outarch = dense.value(meta["general.architecture"])
            check(
                outarch == ("clip" if key == "mmproj" else m.arch),
                "Не совпадает архитектура GGUF",
            )
        else:
            ts = safefile(staged)
        details = {
            "input": m.path.name,
            "output": dst.name,
            "bytes": staged.stat().st_size,
            "sha256": dense.sha(staged),
            "tensor_count": len(ts),
        }
    details.update(
        mode=key, architecture=m.arch, seconds=round(time.monotonic() - start, 2)
    )
    side = tmp / "report.json"
    side.write_text(
        json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    dense.publish(side, report)
    try:
        dense.publish(staged, dst)
    except BaseException:
        report.unlink(missing_ok=True)
        raise
    print("Готово", dst.name, details["sha256"], flush=True)


def contain_children():
    # A terminated Windows worker must not leave Python, CUDA or native tools running.
    if os.name != "nt":
        return
    import ctypes as c
    from ctypes import wintypes as w

    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = w.HANDLE
    job = k.CreateJobObjectW(None, None)
    k.SetInformationJobObject.argtypes = [w.HANDLE, w.INT, c.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]

    class Basic(c.Structure):
        _fields_ = [
            ("times", c.c_longlong * 2),
            ("flags", w.DWORD),
            ("min", c.c_size_t),
            ("max", c.c_size_t),
            ("n", w.DWORD),
            ("affinity", c.c_size_t),
            ("priority", w.DWORD),
            ("schedule", w.DWORD),
        ]

    class Extended(c.Structure):
        _fields_ = [
            ("limits", Basic),
            ("io", c.c_ulonglong * 6),
            ("mem", c.c_size_t * 4),
        ]

    options = Extended()
    options.limits.flags = 0x2000
    if not (
        job
        and k.SetInformationJobObject(job, 9, c.byref(options), c.sizeof(options))
        and k.AssignProcessToJobObject(job, -1)
    ):
        raise c.WinError(c.get_last_error())


def worker(job):
    import traceback

    tmp = Path(job).resolve().parent
    with (tmp / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        try:
            contain_children()
            j = dense.load(Path(job))
            convert(
                j["source"],
                j["key"],
                Path(j["dest"]),
                tmp,
                Path(j["home"]),
                j["threads"],
                log,
                Path(j["profile"]),
                keep_f32_embed=bool(j.get("keep_f32_embed", False)),
                bake_lora=j.get("bake_lora"),
                lora_strength=float(j.get("lora_strength", 1.0)),
            )
        except BaseException as e:
            traceback.print_exc()
            (tmp / "error.txt").write_text(str(e) or type(e).__name__, encoding="utf-8")
            return 1
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__
    return 0


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--profile", type=Path, default=dense.PROFILE)
    p.add_argument("--home", type=Path, default=ROOT)
    p.add_argument("--keep-f32-embed", action="store_true")
    p.add_argument("--bake-lora", type=Path, default=None)
    p.add_argument("--lora-strength", type=float, default=1.0)
    a = p.parse_args()
    m = inspect(a.source)
    print(m.title, m.kind, m.count, m.size, m.modes, m.note, flush=True)
    if a.mode:
        dst = (a.output or m.output(a.mode)).absolute()
        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".sm75-") as tmp:
            convert(
                a.source,
                a.mode,
                dst,
                Path(tmp),
                a.home.resolve(),
                a.threads,
                profile=a.profile,
                keep_f32_embed=a.keep_f32_embed,
                bake_lora=a.bake_lora,
                lora_strength=a.lora_strength,
            )


if __name__ == "__main__":
    cli()
