"""Windows GUI entrypoint; numerical jobs run in a separate, cancellable process."""
import contextlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

APP_NAME = "VegWeave"
LEGACY_APP_NAME = "VegetationMapper"


def application_home():
    root = Path(os.environ.get("VEGWEAVE_HOME") or os.environ.get("VEGETATION_APP_HOME") or
        Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / APP_NAME)
    root.mkdir(parents=True, exist_ok=True)
    return root


def settings_restore_path():
    """Read legacy settings on first launch; later saves use the new home.

    Explicit home overrides stay isolated and never fall back to user settings.
    Legacy settings/logs/caches are not modified or moved.
    """
    path=application_home()/"settings.json"
    if not path.exists() and not (os.environ.get('VEGWEAVE_HOME') or os.environ.get('VEGETATION_APP_HOME')):
        legacy=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/LEGACY_APP_NAME/'settings.json'
        if legacy.is_file():return legacy
    return path


def worker(manifest):
    job_path = Path(manifest)
    job = json.loads(job_path.read_text(encoding="utf-8"))
    log_path = Path(job["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(application_home()/"matplotlib"))
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
    result = {"ok": False, "action": job["action"]}
    from gui_i18n import Language
    t = Language(job.get("language", "ja")).t
    with log_path.open("a", encoding="utf-8", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            from gui_jobs import dispatch
            sys.argv = [job["action"], *job["arguments"]]
            print(t("処理を開始します。"), flush=True)
            # Threads avoid recursively spawning this frozen GUI through loky.
            from joblib import parallel_backend
            with parallel_backend("threading"):
                dispatch(job["action"])
            result["ok"] = True
        except SystemExit as exc:
            result["ok"] = exc.code in (0, None)
            if not result["ok"]:
                result["error"] = t("設定または入力データを確認してください（終了コード {code}）。", code=exc.code)
        except BaseException as exc:
            traceback.print_exc()
            result["error"] = f"{type(exc).__name__}: {exc}"
        print(t("完了しました。" if result["ok"] else "処理に失敗しました。ログを確認してください。"), flush=True)
    job_path.with_suffix(".result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["ok"] else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return worker(sys.argv[2])
    if len(sys.argv) == 3 and sys.argv[1] == "--check-gui":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from gui_app import check_gui
        return check_gui(Path(sys.argv[2]))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(application_home()/"matplotlib"))
    from gui_app import run
    return run()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        raise SystemExit(main())
    except Exception:
        try:
            base = Path(sys.executable).parent if getattr(sys, "frozen", False) else application_home()
            (base/"startup_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        raise
