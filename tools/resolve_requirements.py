#!/usr/bin/env python3
"""
resolve_requirements.py

给定一个由 generate_requirements.py 生成的依赖候选文件（每行一个条目，部分条目可能没有版本号），
尝试自动解析这些没有版本的包：
 - 使用 importlib.metadata.packages_distributions() 将导入名映射到已安装的分发名
 - 使用 importlib.metadata.version() 获取已安装分发的版本
 - 回退到 `pip show` 查询
最终输出一个带版本号的 requirements 文件（尽可能多地解析并标注无法解析的项供人工检查）。

用法：
  python tools\resolve_requirements.py requirements_generated.txt requirements_fixed.txt

"""
import sys
from pathlib import Path
import subprocess
import importlib

def pip_show_version(name):
    try:
        p = subprocess.run([sys.executable, '-m', 'pip', 'show', name], capture_output=True, text=True, check=False)
    except Exception:
        return None
    if p.returncode != 0 or not p.stdout:
        return None
    for ln in p.stdout.splitlines():
        if ln.startswith('Version:'):
            return ln.split(':',1)[1].strip()
        if ln.startswith('Name:'):
            # continue scanning
            continue
    return None


def resolve_line(line, pkg_map):
    ln = line.strip()
    if not ln or ln.startswith('#'):
        return ln
    if '==' in ln or ln.startswith('-e') or ln.startswith('git+') or ln.startswith('http'):
        return ln
    name = ln.split()[0]
    # try package map
    try:
        dists = pkg_map.get(name)
    except Exception:
        dists = None
    if dists:
        # pick first distribution that has version
        for dist in dists:
            try:
                import importlib.metadata as md
                ver = md.version(dist)
                return f'{dist}=={ver}'
            except Exception:
                continue
    # try alternatives: replace _ with -
    alt = name.replace('_','-')
    try:
        dists = pkg_map.get(alt)
    except Exception:
        dists = None
    if dists:
        for dist in dists:
            try:
                import importlib.metadata as md
                ver = md.version(dist)
                return f'{dist}=={ver}'
            except Exception:
                continue

    # try pip show
    ver = pip_show_version(name)
    if ver:
        return f'{name}=={ver}'

    # try importing module and get distribution via packages_distributions
    try:
        mod = __import__(name)
        # get top-level package name
        top = mod.__package__ or mod.__name__
        if top and top != name:
            ver = pip_show_version(top)
            if ver:
                return f'{top}=={ver}'
    except Exception:
        pass

    # unresolved
    return f'# UNRESOLVED: {name}'


def main():
    if len(sys.argv) < 3:
        print('Usage: resolve_requirements.py <input> <output>')
        sys.exit(2)
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if not inp.exists():
        print('Input file not found:', inp)
        sys.exit(1)

    try:
        import importlib.metadata as md
        pkg_map = md.packages_distributions()
    except Exception:
        pkg_map = {}

    lines = inp.read_text(encoding='utf-8').splitlines()
    out_lines = []
    unresolved = []
    for ln in lines:
        ln_strip = ln.strip()
        if not ln_strip:
            continue
        resolved = resolve_line(ln_strip, pkg_map)
        out_lines.append(resolved)
        if resolved.startswith('# UNRESOLVED'):
            unresolved.append(ln_strip)

    out.write_text('\n'.join(out_lines) + '\n', encoding='utf-8')
    print(f'Wrote {len(out_lines)} entries to {out}')
    if unresolved:
        print('\nUnresolved items:')
        for u in unresolved:
            print('  -', u)
        print('\n手动检查这些项（可能是本地源码、标准库或特殊命名），并按需在输出文件中替换为具体分发名和版本')


if __name__ == '__main__':
    main()
