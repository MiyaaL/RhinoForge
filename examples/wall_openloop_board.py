"""Read-only device occupancy checks before controlled Wall inference."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time


def board_occupants(proc_root: Path = Path('/proc')) -> list[dict]:
    watched = {'/dev/rpu', '/dev/mem'}
    users = []
    for process in proc_root.iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        hits = set()
        try:
            for fd in (process / 'fd').iterdir():
                try:
                    target = os.readlink(fd).removesuffix(' (deleted)')
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if target in watched:
                    hits.add(target)
            # Device memory can remain mapped after the FD has been closed.
            for line in (process / 'maps').read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5].removesuffix(' (deleted)') in watched:
                    hits.add(fields[5].removesuffix(' (deleted)'))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError('cannot inspect all board owners; run the default sudo launcher') from error
        if hits:
            try:
                name = (process / 'comm').read_text().strip()
            except (FileNotFoundError, ProcessLookupError):
                name = 'exited'
            users.append({'pid': int(process.name), 'comm': name, 'devices': sorted(hits)})
    return sorted(users, key=lambda item: item['pid'])


def wait_for_board_idle() -> dict:
    if not any(Path(path).exists() for path in ('/dev/rpu', '/dev/mem')):
        raise RuntimeError('RPU device nodes are unavailable; no board inference was started')
    idle_checks = 0
    last_report = 0.0
    while idle_checks < 2:
        users = board_occupants()
        if users:
            idle_checks = 0
            if time.monotonic() - last_report >= 10:
                print('[分拣-openloop] 板卡占用，等待：' + json.dumps(users, ensure_ascii=False), flush=True)
                last_report = time.monotonic()
        else:
            idle_checks += 1
        if idle_checks < 2:
            time.sleep(2)
    receipt = {
        'pid': os.getpid(),
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'idle_checks': idle_checks,
        'checks': ['device FDs', 'device mappings'],
    }
    print('[分拣-openloop] 板卡空闲，开始安装模型', flush=True)
    return receipt


if __name__ == '__main__':
    # Importable occupancy module: the only direct entry point is the
    # configuration probe, which must not import the native backend.
    if '--check-config' in sys.argv[1:]:
        print('configuration OK: wall_openloop_board device occupancy probe')
        raise SystemExit(0)
    print('usage: python -c "from wall_openloop_board import wait_for_board_idle"')
    raise SystemExit(2)
