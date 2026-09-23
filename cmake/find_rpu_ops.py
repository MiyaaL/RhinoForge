"""Locate this interpreter's installed SDK without importing its board runtime."""
from pathlib import Path
import sysconfig


def main() -> None:
    for location in dict.fromkeys(
        sysconfig.get_path(key) for key in ("platlib", "purelib")
    ):
        prefix = Path(location) / "rpu_ops" / "_sdk"
        if not prefix.exists():
            continue
        config = prefix / "lib" / "cmake" / "rpu_ops"
        if not (config / "rpu_opsConfig.cmake").is_file():
            raise RuntimeError(f"incomplete rpu-ops SDK at {prefix}; reinstall rpu-ops")
        print(config.resolve())
        return


if __name__ == "__main__":
    main()
