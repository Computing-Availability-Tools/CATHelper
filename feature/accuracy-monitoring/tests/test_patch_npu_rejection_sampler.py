"""NPU rejection_sampler 补丁脚本单元测试（tools/patch_npu_rejection_sampler.py）。

脚本为自包含单文件（tools/ 不是包），经 importlib 按路径加载；
设备探测/验证等外部依赖以模块级函数呈现，便于 monkeypatch。
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

_TOOLS = (
    Path(__file__).resolve().parent.parent / "tools" / "patch_npu_rejection_sampler.py"
)
_spec = importlib.util.spec_from_file_location("patch_npu_rejection_sampler", _TOOLS)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

# 真实文件形态样例：8 空格缩进 + 前置注释 + 其它无关 masked_fill_ 调用
SAMPLE_SRC = '''import torch
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID


class RejectionSampler:
    def _get_logprobs_tensors(self, max_num_logprobs, metadata, logits,
                              target_logits, bonus_logits, sampled_token_ids):
        final_logits = torch.zeros_like(logits, dtype=torch.float32)

        # Apply allowed token ids.
        if sampling_metadata.allowed_token_ids_mask is not None:
            token_mask = sampling_metadata.allowed_token_ids_mask[repeat_indices]
            logits.masked_fill_(token_mask, float("-inf"))

        accepted_tokens = sampled_token_ids.clone().flatten()
        # we replace rejected token ids with 0 to avoid gather_logprobs error
        accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0

        accepted_logits = final_logits[accepted_logit_indices]
        return self.sampler.gather_logprobs(
            accepted_logprobs, max_num_logprobs,
            accepted_tokens.to(torch.int64),
        )
'''

PATCHED_LINE = (
    "        accepted_tokens = accepted_tokens.masked_fill("
    "accepted_tokens == PLACEHOLDER_TOKEN_ID, 0)"
)


@pytest.fixture
def target_file(tmp_path):
    """按真实形态构造样例目标文件，返回路径。"""
    p = tmp_path / "v1" / "sample" / "rejection_sampler.py"
    p.parent.mkdir(parents=True)
    p.write_text(SAMPLE_SRC, encoding="utf-8")
    return p


def _route_locate_to(monkeypatch, p):
    """让 locate_target_file 指向指定样例文件（绕开真实 vllm 环境）。"""
    monkeypatch.setattr(mod, "locate_target_file", lambda: str(p))


# --------------------------- 内容判定 --------------------------- #

def test_classify_old_statement(target_file):
    has_func, n_old, has_patched = mod.classify_content(
        Path(target_file).read_text(encoding="utf-8")
    )
    assert has_func and n_old == 1 and not has_patched


def test_classify_patched_statement(target_file):
    src = Path(target_file).read_text(encoding="utf-8")
    src = mod.STMT_RE.sub(mod.REPLACEMENT, src)
    has_func, n_old, has_patched = mod.classify_content(src)
    assert has_func and n_old == 0 and has_patched


def test_classify_ignores_unrelated_masked_fill(target_file):
    """文件中其它 masked_fill_ 调用（allowed_token_ids 路径）不得误判为已补丁。"""
    src = Path(target_file).read_text(encoding="utf-8")
    assert "logits.masked_fill_(token_mask" in src
    _, _, has_patched = mod.classify_content(src)
    assert not has_patched


def test_classify_unknown_form():
    src = "def _get_logprobs_tensors(self):\n    return None\n"
    has_func, n_old, has_patched = mod.classify_content(src)
    assert has_func and n_old == 0 and not has_patched


def test_stmt_regex_tolerates_whitespace():
    """容忍空白差异（tab/多空格/紧凑写法）。"""
    for line in (
        "    accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0",
        "\taccepted_tokens[accepted_tokens==PLACEHOLDER_TOKEN_ID]=0",
        "        accepted_tokens[ accepted_tokens == PLACEHOLDER_TOKEN_ID ] = 0",
    ):
        src = f"class A:\n    def _get_logprobs_tensors(self):\n{line}\n"
        _, n_old, _ = mod.classify_content(src)
        assert n_old == 1, line


# --------------------------- 替换与备份 --------------------------- #

def test_apply_patch_replaces_preserving_indent_and_comment(target_file):
    rc, detail = mod.apply_patch(str(target_file), check_only=False)
    assert rc == 0 and "替换成功" in detail
    out = target_file.read_text(encoding="utf-8")
    assert PATCHED_LINE in out
    # 缩进保留 + 注释保留
    assert "        # we replace rejected token ids with 0" in out
    assert "accepted_tokens[accepted_tokens == PLACEHOLDER_TOKEN_ID] = 0" not in out
    # 无关 masked_fill_ 行不受影响
    assert "logits.masked_fill_(token_mask, float(\"-inf\"))" in out
    # 一次性备份
    orig = Path(str(target_file) + ".orig")
    assert orig.exists() and orig.read_text(encoding="utf-8") == SAMPLE_SRC


def test_apply_patch_idempotent(target_file):
    rc1, _ = mod.apply_patch(str(target_file), check_only=False)
    mtime1 = os.stat(target_file).st_mtime_ns
    rc2, detail2 = mod.apply_patch(str(target_file), check_only=False)
    assert rc1 == 0 and rc2 == 0
    assert "幂等跳过" in detail2
    assert os.stat(target_file).st_mtime_ns == mtime1  # 二次执行不改动文件


def test_apply_patch_check_only_no_write(target_file):
    before = target_file.read_text(encoding="utf-8")
    rc, detail = mod.apply_patch(str(target_file), check_only=True)
    assert rc == 0 and "dry-run" in detail
    assert target_file.read_text(encoding="utf-8") == before
    assert not Path(str(target_file) + ".orig").exists()


def test_apply_patch_backup_not_overwritten(target_file):
    mod.apply_patch(str(target_file), check_only=False)
    orig = Path(str(target_file) + ".orig")
    first = orig.read_text(encoding="utf-8")
    # 手动破坏补丁后内容，再次 apply：.orig 必须仍是原始内容
    target_file.write_text(SAMPLE_SRC, encoding="utf-8")
    mod.apply_patch(str(target_file), check_only=False)
    assert orig.read_text(encoding="utf-8") == first == SAMPLE_SRC


def test_apply_patch_verify_fail_auto_restore(target_file, monkeypatch):
    """验证失败 → 自动回滚到 .orig，rc=2。"""
    monkeypatch.setattr(mod, "verify_patched", lambda p: (False, "boom"))
    rc, detail = mod.apply_patch(str(target_file), check_only=False)
    assert rc == 2 and "已自动回滚" in detail
    assert target_file.read_text(encoding="utf-8") == SAMPLE_SRC
    # 回滚后重新 apply（验证恢复为可通过）→ 成功
    monkeypatch.setattr(
        mod, "verify_patched", lambda p: (True, "VERIFY_OK (6, 6)")
    )
    rc2, detail2 = mod.apply_patch(str(target_file), check_only=False)
    assert rc2 == 0 and "替换成功" in detail2


def test_apply_patch_missing_function(tmp_path):
    p = tmp_path / "rejection_sampler.py"
    p.write_text("def other():\n    pass\n", encoding="utf-8")
    rc, detail = mod.apply_patch(str(p), check_only=False)
    assert rc == 1 and "_get_logprobs_tensors" in detail


def test_apply_patch_upstream_already_fixed(tmp_path):
    p = tmp_path / "rejection_sampler.py"
    p.write_text(
        "def _get_logprobs_tensors(self):\n"
        "    accepted_tokens = accepted_tokens.clamp_(min=0)\n",
        encoding="utf-8",
    )
    rc, detail = mod.apply_patch(str(p), check_only=False)
    assert rc == 1 and "未命中旧 setitem 语句" in detail


# --------------------------- 原子写/权限 --------------------------- #

def test_atomic_write_preserves_mode(tmp_path):
    p = tmp_path / "f.py"
    p.write_text("x = 1\n", encoding="utf-8")
    os.chmod(p, 0o640)
    mod._atomic_write(str(p), "x = 2\n")
    assert p.read_text(encoding="utf-8") == "x = 2\n"
    assert stat_mode(p) == 0o640


def stat_mode(p):
    import stat as s

    return s.S_IMODE(os.stat(p).st_mode)


# --------------------------- 回滚 --------------------------- #

def test_restore_roundtrip(target_file):
    mod.apply_patch(str(target_file), check_only=False)
    patched = target_file.read_text(encoding="utf-8")
    assert patched != SAMPLE_SRC
    rc, detail = mod.restore(str(target_file))
    assert rc == 0
    assert target_file.read_text(encoding="utf-8") == SAMPLE_SRC
    # 回滚后可再次 apply（备份仍为原始内容）
    rc2, _ = mod.apply_patch(str(target_file), check_only=False)
    assert rc2 == 0


def test_restore_missing_backup(tmp_path):
    p = tmp_path / "rejection_sampler.py"
    p.write_text(SAMPLE_SRC, encoding="utf-8")
    rc, detail = mod.restore(str(p))
    assert rc == 2 and "备份不存在" in detail


# --------------------------- 路径定位 --------------------------- #

def test_locate_target_file_with_fake_pkg_root(tmp_path, monkeypatch):
    pkg = tmp_path / "vllm"
    (pkg / "v1" / "sample").mkdir(parents=True)
    f = pkg / "v1" / "sample" / "rejection_sampler.py"
    f.write_text(SAMPLE_SRC, encoding="utf-8")
    monkeypatch.setattr(mod, "_find_pkg_root", lambda: str(pkg))
    assert mod.locate_target_file() == str(f)


def test_locate_target_file_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "_find_pkg_root", lambda: str(tmp_path))
    assert mod.locate_target_file() is None


def test_find_pkg_root_none(monkeypatch):
    monkeypatch.setattr(
        mod.importlib.util, "find_spec", lambda name: None
    )
    assert mod._find_pkg_root() is None


# --------------------------- CLI 主流程 --------------------------- #

def _run_main(monkeypatch, argv, *, npu=True, verify=None):
    monkeypatch.setattr(mod, "probe_is_npu", lambda: npu)
    if verify is not None:
        monkeypatch.setattr(mod, "verify_patched", lambda p: verify)


def test_main_skip_non_npu(target_file, monkeypatch, capsys):
    _route_locate_to(monkeypatch, target_file)
    _run_main(monkeypatch, [], npu=False)
    rc = mod.main(["--check"])
    assert rc == 1
    assert "非 NPU" in capsys.readouterr().out


def test_main_apply_end_to_end(target_file, monkeypatch, capsys):
    _route_locate_to(monkeypatch, target_file)
    _run_main(
        monkeypatch, [], verify=(True, "VERIFY_OK (6, 6)")
    )
    rc = mod.main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "替换成功" in out and "重启" in out
    assert PATCHED_LINE in target_file.read_text(encoding="utf-8")


def test_main_verify_fail_rc2_and_restored(target_file, monkeypatch):
    _route_locate_to(monkeypatch, target_file)
    _run_main(monkeypatch, [], verify=(False, "rc=1\nboom"))
    rc = mod.main([])
    assert rc == 2
    assert target_file.read_text(encoding="utf-8") == SAMPLE_SRC


def test_main_restore(target_file, monkeypatch, capsys):
    _route_locate_to(monkeypatch, target_file)
    monkeypatch.setattr(mod, "probe_is_npu", lambda: True)
    monkeypatch.setattr(mod, "verify_patched", lambda p: (True, "VERIFY_OK"))
    assert mod.main([]) == 0  # apply（验证 monkeypatch 为可通过）
    # --restore：无门控回滚到 .orig
    assert mod.main(["--restore"]) == 0
    assert target_file.read_text(encoding="utf-8") == SAMPLE_SRC


def test_main_restore_no_file(monkeypatch, capsys):
    monkeypatch.setattr(mod, "locate_target_file", lambda: None)
    assert mod.main(["--restore"]) == 2
    assert "未定位到" in capsys.readouterr().out
