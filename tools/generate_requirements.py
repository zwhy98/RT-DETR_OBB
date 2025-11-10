#!/usr/bin/env python3
"""
generate_requirements.py

扫描项目（类似 pipreqs），提取实用的第三方包名，再根据当前 Python 环境的 pip freeze 为这些包加上版本号，生成干净的 requirements.txt。

用法示例：
  python tools\generate_requirements.py --project . --output requirements_clean.txt

可选：安装 pipreqs 后脚本会优先使用 pipreqs 来识别依赖，失败时回退到简单的静态分析。
"""
import argparse
import subprocess
import sys
import re
from pathlib import Path


COMMON_STDLib = set([
    # 常见标准库或不需列入 requirements 的包
    'sys','os','re','json','math','time','pathlib','typing','itertools','collections',
    'logging','threading','subprocess','datetime','functools','urllib','http','email',
    'unittest','argparse','inspect','asyncio'
])


def run_pipreqs_print(project_path: Path):
    """尝试使用 pipreqs 的 --print 输出依赖列表（每行一个包）。"""
    try:
        p = subprocess.run([sys.executable, '-m', 'pipreqs', str(project_path), '--print'],
                           capture_output=True, text=True, check=True)
        out = p.stdout
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.strip().startswith('#')]
        return lines
    except Exception:
        return None


def simple_import_scan(project_path: Path):
    """简单静态扫描 .py 文件中的 import/from 语句，提取顶级模块名作为依赖候选。
    这是一个启发式方法，可能会漏掉动态导入或隐藏导入。
    """
    imports = set()
    py_files = list(project_path.rglob('*.py'))
    for p in py_files:
        try:
            text = p.read_text(encoding='utf-8')
        except Exception:
            try:
                text = p.read_text(encoding='latin-1')
            except Exception:
                continue
        for m in re.findall(r'^[ \t]*(?:from|import)\s+([A-Za-z0-9_\.]+)', text, flags=re.M):
            top = m.split('.')[0]
            if top and not top.startswith('_'):
                imports.add(top)
    # 过滤标准库名和本地包名（如果项目目录名出现在导入中）
    project_name = project_path.name
    candidates = sorted(x for x in imports if x not in COMMON_STDLib and x != project_name)
    return candidates


def get_pip_freeze_mapping():
    """返回一个 dict 映射：小写包名 -> freeze 行（例如 'numpy' -> 'numpy==1.24.0'）。"""
    try:
        p = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        print('Error running pip freeze:', e, file=sys.stderr)
        return {}
    mapping = {}
    for ln in p.stdout.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        # handle normal 'pkg==ver'
        if '==' in ln:
            name = ln.split('==', 1)[0].lower()
            mapping[name] = ln
        elif ln.startswith('-e ') or ln.startswith('--editable '):
            # -e git+...#egg=packagename 或 -e path
            m = re.search(r'#egg=([^&\n\r]+)', ln)
            if m:
                name = m.group(1).lower()
                mapping[name] = ln
            else:
                # try to find egg in path (best-effort)
                continue
        else:
            # other forms (URL, wheel) - try to extract name
            m = re.match(r'([^=<>!~\[\]]+)', ln)
            if m:
                name = m.group(1).lower()
                mapping[name] = ln
    return mapping


def resolve_versions(candidates, freeze_map):
    pinned = []
    unresolved = []
    for pkg in candidates:
        key = pkg.lower()
        if key in freeze_map:
            pinned.append(freeze_map[key])
        else:
            # 尝试更灵活匹配（例如 package names with hyphens vs underscores）
            alt = key.replace('_', '-')
            if alt in freeze_map:
                pinned.append(freeze_map[alt])
            else:
                unresolved.append(pkg)
    return pinned, unresolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', '-p', default='.', help='项目路径，默认当前目录')
    parser.add_argument('--output', '-o', default='requirements_generated.txt', help='输出文件名')
    parser.add_argument('--no-pin', action='store_true', help='只写包名，不加版本')
    parser.add_argument('--keep-editable', action='store_true', help='保留 pip freeze 中的 -e 行')
    args = parser.parse_args()

    project_path = Path(args.project).resolve()
    out_path = Path(args.output)

    print(f'Scanning project: {project_path}')

    # 1) 尝试 pipreqs
    reqs = run_pipreqs_print(project_path)
    if reqs is not None:
        print('Used pipreqs to detect imports')
        candidates = []
        for ln in reqs:
            # pipreqs 输出可能包含版本或注释，取包名
            pkg = ln.strip()
            if pkg and not pkg.startswith('#'):
                name = re.split('[=<>]', pkg)[0].strip()
                candidates.append(name)
    else:
        print('pipreqs not available or failed, using simple static scan')
        candidates = simple_import_scan(project_path)

    print(f'Candidates detected ({len(candidates)}):', ', '.join(candidates[:30]) + (', ...' if len(candidates)>30 else ''))

    # 2) 获取 pip freeze 映射
    freeze_map = get_pip_freeze_mapping()

    # 3) 解析并写入
    pinned, unresolved = resolve_versions(candidates, freeze_map)

    lines = []
    if args.no_pin:
        lines = sorted(set(candidates))
    else:
        lines = pinned
        # 把未解析到版本的包写成包名（用户可手动补齐）
        for u in unresolved:
            lines.append(u)

    # 可选地追加 freeze 中的 -e 行（editable），如果用户需要
    if args.keep_editable:
        for v in freeze_map.values():
            if v.startswith('-e ') or v.startswith('--editable '):
                lines.append(v)

    # 去重并写入
    final = []
    seen = set()
    for ln in lines:
        ln = ln.strip()
        if not ln or ln in seen:
            continue
        final.append(ln)
        seen.add(ln)

    out_path.write_text('\n'.join(final) + '\n', encoding='utf-8')
    print(f'Wrote {len(final)} entries to {out_path}')
    if unresolved:
        print('\nUnresolved packages (no matching pip freeze entry):')
        for u in unresolved:
            print('  -', u)
        print('\n请在输出文件中手动确认这些包的版本，或在干净环境中安装并重新运行以获得精确定义')


if __name__ == '__main__':
    main()
