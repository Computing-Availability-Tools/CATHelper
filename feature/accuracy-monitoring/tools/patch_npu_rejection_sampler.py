#!/usr/bin/env python3
"""NPU rejection_sampler 性能补丁脚本（自包含，vllm serve 拉起前执行）。

问题背景：同时开启投机解码与 logprobs 采样时，vLLM 的
vllm/v1/sample/rejection_sampler.py::_get_logprobs_tensors() 中

    accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0

在 NPU 上经 pytorch 公共前端 THPVariable_setitem() 触发 D2H/stream 同步，
实测相比基准端到端延时多 50%（GPU 无此问题）。替换为语义等价的
masked_fill 重绑定写法可消除该瓶颈（本机已实测输出逐张量一致）：

    accepted_tokens = accepted_tokens.masked_fill(
        accepted_tokens == PLACEHOLDER_TOKEN_ID, 0)

执行时机：必须在 `vllm serve` 拉起**之前**执行——worker 子进程在加载
model_runner 时即完成该模块的 import（sys.modules 进程私有），服务运行中
打磁盘补丁对当次运行无效，重启后才生效。

判定顺序（四步，全部命中才动手；内容判定为唯一事实，与检测模式/版本无关）：
  1. 设备判定：torch_npu 可导入且 npu.is_available() → NPU（GPU/CPU 跳过）
  2. 路径定位：importlib.util.find_spec("vllm") 定位包根 →
     <pkg>/v1/sample/rejection_sampler.py 存在
  3. 函数判定：文件含 _get_logprobs_tensors 函数定义
  4. 语句判定：命中旧 setitem 语句（容忍空白差异）→ 备份 .orig →
     原子替换 → 功能验证（失败自动回滚）

适用场景（详见 README.md「NPU 性能补丁」说明）：NPU 上开启 logprob 检测
（logprobs 采样）+ 投机解码；PD 分离 D 节点同样直接执行（脚本自包含）。

安全纪律：幂等（已补丁直接跳过）；一次性 .orig 备份（已存在不覆盖）；
原子写（tempfile + os.replace，保留权限）；--check 只读 dry-run；
--restore 从 .orig 回滚；无 env 开关、无版本判定（内容判定为唯一事实）。

用法：
  python tools/patch_npu_rejection_sampler.py --check    # 只读 dry-run
  python tools/patch_npu_rejection_sampler.py            # 执行补丁（默认）
  python tools/patch_npu_rejection_sampler.py --restore  # 从 .orig 回滚

退出码：0=applied/already-patched/restore 成功  1=skipped（非错误）  2=failed
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import py_compile
import re
import shutil
import stat as stat_m
import subprocess
import sys
import tempfile

TARGET_REL = ("v1", "sample", "rejection_sampler.py")

# 旧语句（容忍空白差异）：accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0
STMT_RE = re.compile(
    r"^([ \t]*)accepted_tokens\s*\[\s*accepted_tokens\s*==\s*"
    r"PLACEHOLDER_TOKEN_ID\s*\]\s*=\s*0[ \t]*$",
    re.M,
)
REPLACEMENT = (
    r"\1accepted_tokens = accepted_tokens.masked_fill("
    r"accepted_tokens == PLACEHOLDER_TOKEN_ID, 0)"
)
# 已补丁形态（masked_fill 重绑定 / 原位两种变体均视为已打补丁）；
# 锚定 accepted_tokens 上下文，避免误匹配文件中其它无关的 masked_fill_ 调用
PATCHED_RE = re.compile(
    r"^[ \t]*accepted_tokens\s*=\s*accepted_tokens\s*\.\s*masked_fill_?\s*\("
    r"\s*accepted_tokens\s*==\s*PLACEHOLDER_TOKEN_ID",
    re.M,
)
FUNC_RE = re.compile(r"def\s+_get_logprobs_tensors\s*\(")

VERIFY_TIMEOUT_S = 300

# 补丁后功能验证：子进程加载补丁后的真实模块，构造含被拒 draft 的投机解码
# 现场，调用真实 _get_logprobs_tensors。清零未生效时 gather(-1) 必然抛异常，
# 因此"无异常跑通"即等价于"占位符已正确清零"。
VERIFY_CODE = r"""
import torch
from vllm.v1.sample.rejection_sampler import RejectionSampler, PLACEHOLDER_TOKEN_ID
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

drafts = [[10, 20], [30]]
sampled = torch.tensor(
    [[10, 20, 77], [30, PLACEHOLDER_TOKEN_ID, 88]], dtype=torch.int32)
gen = torch.Generator().manual_seed(0)
num_tokens, batch = 3, 2
rows = num_tokens + batch
VOCAB, MAX_LP = 100, 5
meta = SpecDecodeMetadata.make_dummy(drafts, torch.device("cpu"))
meta.target_logits_indices = torch.arange(num_tokens, dtype=torch.int32)
meta.bonus_logits_indices = torch.arange(num_tokens, rows, dtype=torch.int32)
rs = RejectionSampler(Sampler())
out = rs._get_logprobs_tensors(
    MAX_LP, meta,
    torch.randn(rows, VOCAB, generator=gen),
    torch.randn(num_tokens, VOCAB, generator=gen),
    torch.randn(batch, VOCAB, generator=gen),
    sampled,
)
assert tuple(out.logprob_token_ids.shape) == (6, 6)
print("VERIFY_OK", tuple(out.logprob_token_ids.shape))
"""

TAG = "[npu-patch]"


def log(msg: str) -> None:
    print(f"{TAG} {msg}", flush=True)


# --------------------------- 五步判定 --------------------------- #

def probe_is_npu() -> bool:
    """步骤 1：NPU 判定 = torch_npu 可导入且可用。

    vllm.platforms.current_platform.is_npu() 在部分构建下不可靠，不作判据。
    lazy import：模块级零副作用，GPU 环境无 torch_npu → ImportError → False。
    """
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    try:
        return bool(torch_npu.npu.is_available())
    except Exception:
        return False


def _find_pkg_root() -> str | None:
    """经 find_spec 定位 vllm 包根（top-level find_spec 不执行包体）。"""
    try:
        spec = importlib.util.find_spec("vllm")
    except Exception:
        return None
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.abspath(spec.origin))


def locate_target_file() -> str | None:
    """步骤 2：定位目标文件 <vllm包根>/v1/sample/rejection_sampler.py。"""
    root = _find_pkg_root()
    if root is None:
        return None
    path = os.path.join(root, *TARGET_REL)
    return path if os.path.isfile(path) else None


def classify_content(src: str) -> tuple[bool, int, bool]:
    """步骤 4/5 内容判定：返回 (函数存在, 旧语句数, 已补丁)。"""
    return (
        bool(FUNC_RE.search(src)),
        len(STMT_RE.findall(src)),
        bool(PATCHED_RE.search(src)),
    )


# --------------------------- 补丁执行 --------------------------- #

def _atomic_write(path: str, content: str) -> None:
    """同目录临时文件 + os.replace 原子落盘，保留权限/属主（mtime 必然更新，
    CPython 按 mtime 自动重编译，无需手动清 __pycache__）。"""
    st = os.stat(path)
    fd, tmp = tempfile.mkstemp(
        dir=os.path.dirname(path), prefix=".npu_patch_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, stat_m.S_IMODE(st.st_mode))
        try:
            os.chown(tmp, st.st_uid, st.st_gid)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _clean_pycache(path: str) -> None:
    """防御性清理目标模块的 __pycache__ 条目（best-effort）。"""
    pc = os.path.join(os.path.dirname(path), "__pycache__")
    try:
        if not os.path.isdir(pc):
            return
        base = os.path.splitext(os.path.basename(path))[0]
        for fn in os.listdir(pc):
            if fn.startswith(base) and fn.endswith(".pyc"):
                os.unlink(os.path.join(pc, fn))
    except OSError:
        pass


def run_verify_subprocess(path: str) -> tuple[bool, str]:
    """子进程功能验证（fresh interpreter 加载补丁后模块，无 sys.modules 缓存）。"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", VERIFY_CODE],
            capture_output=True,
            text=True,
            timeout=VERIFY_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return False, f"功能验证超时(>{VERIFY_TIMEOUT_S}s)"
    if proc.returncode == 0 and "VERIFY_OK" in proc.stdout:
        return True, proc.stdout.strip().splitlines()[-1]
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    return False, "rc={}\n{}".format(proc.returncode, "\n".join(tail[-8:]))


def verify_patched(path: str) -> tuple[bool, str]:
    """两级验证：语法（py_compile）+ 功能（子进程真实调用）。"""
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as exc:
        return False, f"py_compile 失败: {exc}"
    return run_verify_subprocess(path)


def apply_patch(path: str, check_only: bool) -> tuple[int, str]:
    """步骤 3/4：判定 + 备份 + 原子替换 + 验证（失败自动回滚）。

    返回 (rc, detail)：0=applied/already-patched 1=skipped 2=failed。
    """
    with open(path, encoding="utf-8") as f:
        src = f.read()
    has_func, n_old, has_patched = classify_content(src)
    if not has_func:
        return 1, "文件不含 _get_logprobs_tensors 函数定义（语句形态变更？）"
    if has_patched:
        return 0, "已打补丁（masked_fill 重绑定形态），幂等跳过"
    if n_old == 0:
        return 1, "未命中旧 setitem 语句（可能上游已修复），跳过并记录原文供排查"

    if check_only:
        return 0, f"dry-run: 将替换 {n_old} 处旧语句为 masked_fill 重绑定版"

    orig = path + ".orig"
    if not os.path.exists(orig):
        shutil.copy2(path, orig)
        log(f"备份完成: {orig}")
    else:
        log(f"备份已存在(不覆盖): {orig}")

    new_src = STMT_RE.sub(REPLACEMENT, src)
    log(f"命中旧语句 {n_old} 处，执行替换...")
    _atomic_write(path, new_src)
    _clean_pycache(path)

    ok, detail = verify_patched(path)
    if not ok:
        shutil.copy2(orig, path)
        _clean_pycache(path)
        return 2, f"功能验证失败，已自动回滚。验证详情:\n{detail}"
    return 0, f"替换成功且功能验证通过 ({detail})"


def restore(path: str) -> tuple[int, str]:
    """从 <path>.orig 回滚（无门控；回滚本身不需要设备/模式判定）。"""
    orig = path + ".orig"
    if not os.path.exists(orig):
        return 2, f"备份不存在: {orig}"
    with open(orig, encoding="utf-8") as f:
        _atomic_write(path, f.read())
    _clean_pycache(path)
    return 0, f"已从 {orig} 回滚"


# --------------------------- CLI --------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NPU rejection_sampler 性能补丁（拉起 vllm serve 前执行）"
    )
    parser.add_argument("--check", action="store_true", help="只读 dry-run，不做任何修改")
    parser.add_argument("--restore", action="store_true", help="从 .orig 备份回滚")
    args = parser.parse_args(argv)

    log("=== NPU rejection_sampler 性能补丁 ===")

    if args.restore:
        path = locate_target_file()
        if path is None:
            log("未定位到 rejection_sampler.py，无法回滚")
            return 2
        rc, detail = restore(path)
        log(("成功: " if rc == 0 else "失败: ") + detail)
        return rc

    # 步骤 1：设备判定（NPU 才继续）
    if not probe_is_npu():
        log("1/4 设备判定: 非 NPU 环境（无 torch_npu 或不可用）→ 跳过（GPU 无此问题）")
        return 1
    log("1/4 设备判定: NPU")

    # 步骤 2：路径定位
    path = locate_target_file()
    if path is None:
        log(f"2/4 路径定位: 未找到 {'/'.join(TARGET_REL)} → 跳过")
        return 1
    log(f"2/4 路径定位: {path}")

    # 步骤 3/4：函数 + 语句判定与执行
    try:
        rc, detail = apply_patch(path, check_only=args.check)
    except Exception as exc:  # 探测/写入异常 → failed
        log(f"失败: {type(exc).__name__}: {exc}")
        return 2
    log(("3/4+4/4(dry-run) " if args.check else "3/4+4/4 ") + detail)
    if rc == 0 and not args.check and "替换成功" in detail:
        log("注意: 对已在运行的 vllm 实例无效（worker 已加载旧代码），重启 vllm serve 后生效")
    return rc


if __name__ == "__main__":
    sys.exit(main())
