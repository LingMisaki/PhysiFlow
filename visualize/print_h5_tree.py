#!/usr/bin/env python3
"""
在终端打印 HDF5 文件的层级结构（不依赖 matplotlib，不读取具体数据）。

功能：
- 仅输出组/数据集的名称、形状、dtype，不显示内容。
- 支持限制递归深度，便于快速查看“表头”。

示例：
    python visualize/print_h5_tree.py --h5 /path/to/file.h5 --max-depth 2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import h5py


def format_label(name: str, obj: h5py.Group | h5py.Dataset, hidden_children: int) -> str:
    """生成单行标签，不包含缩进/前缀。"""
    if isinstance(obj, h5py.Group):
        suffix = "/"
        if hidden_children:
            suffix += f" (+{hidden_children} more)"
        return f"{name}{suffix}"

    # Dataset
    parts = []
    if hasattr(obj, "shape"):
        parts.append(f"shape={obj.shape}")
    if hasattr(obj, "dtype"):
        parts.append(f"dtype={obj.dtype}")
    extra = f" ({', '.join(parts)})" if parts else ""
    return f"{name}{extra}"


def iter_children(group: h5py.Group) -> Iterable[str]:
    """子节点遍历顺序：保持原顺序（h5py keys 已按插入顺序存储）。"""
    return group.keys()


def print_tree(obj, name: str, depth: int, max_depth: Optional[int], prefix: str, is_last: bool):
    """递归打印树。"""
    connector = "`-- " if is_last else "+-- "
    child_prefix = "    " if is_last else "|   "

    hidden = 0
    if isinstance(obj, h5py.Group) and max_depth is not None and depth >= max_depth:
        hidden = len(obj)

    print(f"{prefix}{connector}{format_label(name, obj, hidden)}")

    if isinstance(obj, h5py.Group) and (max_depth is None or depth < max_depth):
        keys = list(iter_children(obj))
        for i, key in enumerate(keys):
            child = obj[key]
            last = i == len(keys) - 1
            print_tree(child, key, depth + 1, max_depth, prefix + child_prefix, last)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="终端打印 HDF5 文件的树状结构（仅标签/表头）")
    parser.add_argument("--h5", type=Path, required=True, help="输入 H5 路径")
    parser.add_argument("--max-depth", type=int, default=None, help="最大递归深度（默认无限制）")
    return parser.parse_args()


def main():
    args = parse_args()
    h5_path: Path = args.h5
    if not h5_path.exists():
        raise FileNotFoundError(h5_path)

    with h5py.File(h5_path, "r") as f:
        print(format_label(h5_path.name, f, 0))
        # root 子节点打印
        root_keys = list(iter_children(f))
        for i, key in enumerate(root_keys):
            child = f[key]
            last = i == len(root_keys) - 1
            print_tree(child, key, 1, args.max_depth, "", last)


if __name__ == "__main__":
    main()
