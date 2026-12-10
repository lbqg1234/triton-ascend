# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Explicit ICache hint: frontend contracts, adapter IR, compilation and writeback."""
import pytest
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import compile_offline, lower_offline, check_kernel_binary
from triton._C.libtriton import ir, passes


@tla.jit
def _hint(length: tl.constexpr):
    tla.icache_preload(length)


@tla.jit
def icache_writeback(Out, LENGTH: tl.constexpr, HELPER: tl.constexpr):
    out = tla.view(Out, (1, ))
    with tla.scope.vector():
        if HELPER:
            _hint(LENGTH)
        else:
            tla.icache_preload(LENGTH)
        tla.store_scalar(out, 42)


@tla.jit
def _scoped_hint(LENGTH: tl.constexpr, MODE: tl.constexpr, HELPER: tl.constexpr):
    if MODE == "cube":
        with tla.scope.cube():
            _hint(LENGTH)
    elif MODE == "simd":
        with tla.scope.simd():
            if HELPER:
                _hint(LENGTH)
            else:
                tla.icache_preload(LENGTH)
    else:
        with tla.scope.simt(mode="thread", num_warps=1):
            if HELPER:
                _hint(LENGTH)
            else:
                tla.icache_preload(LENGTH)


@tla.jit
def _runtime_hint(length):
    tla.icache_preload(length)


@tla.jit
def _control_hints(cond, count):
    with tla.scope.vector():
        tla.icache_preload(1)
        tla.icache_preload(1)
        if cond:
            _hint(2)
        for i in range(count):
            _hint(3)


def _lower(fn, signature, constants, output_dir=None):
    module, ctx = compile_offline(fn, signature, constants)
    return lower_offline(module, ctx, output_dir=output_dir)


@pytest.mark.parametrize("length", [1, 8])
@pytest.mark.parametrize("helper", [False, True])
def test_ir(length, helper, output_dir=None):
    module = _lower(icache_writeback, {"Out": "*i32"}, dict(LENGTH=length, HELPER=helper), output_dir)
    text = str(module)
    assert text.count("hivm.hir.icache_preload") == 1
    assert f"length = {length} : i32" in text
    assert "ascend.icache_preload" not in text and "tt.call" not in text
    assert "hacc.entry" in text and "#hacc.function_kind<DEVICE>" in text
    assert "memref.store" in text


def test_cube_limit():
    text = str(_lower(_scoped_hint, {}, dict(LENGTH=16, MODE="cube", HELPER=True)))
    assert "hivm.hir.icache_preload {length = 16 : i32}" in text
    assert "#hivm.func_core_type<AIC>" in text


def test_control_flow_preserved():
    module = _lower(_control_hints, {"cond": "i1", "count": "i32"}, {})
    pm = ir.pass_manager(module.context)
    passes.common.add_cse(pm)
    pm.run(module, "module")
    hints = []
    module.walk(lambda op: hints.append(op) if op.get_name() == "hivm.hir.icache_preload" else None)
    assert len(hints) == 4
    text = str(module)
    assert "scf.if" in text and "scf.for" in text
    # Two identical straight-line hints survive canonicalization/CSE. The helper
    # requests stay under their original branch/loop after inlining.
    assert text.count("length = 1 : i32") == 2
    assert text.index("scf.if") < text.index("length = 2 : i32") < text.index("scf.for")
    assert text.index("scf.for") < text.index("length = 3 : i32")


@pytest.mark.parametrize("length", [True, False, 1.0, "1"])
def test_noninteger_rejected(length):
    with pytest.raises(Exception, match="icache_preload length must be a compile-time integer"):
        compile_offline(icache_writeback, {"Out": "*i32"}, dict(LENGTH=length, HELPER=False))


@pytest.mark.parametrize("length", [0, -1, 17, 2**40])
def test_range_rejected(length):
    with pytest.raises(Exception, match=r"icache_preload length must be in \[1, 16\]"):
        compile_offline(icache_writeback, {"Out": "*i32"}, dict(LENGTH=length, HELPER=False))


def test_runtime_rejected():
    with pytest.raises(Exception, match="icache_preload length must be a compile-time integer"):
        compile_offline(_runtime_hint, {"length": "i32"}, {})


@pytest.mark.parametrize("mode", ["simd", "simt"])
@pytest.mark.parametrize("helper", [False, True])
def test_vf_rejected(mode, helper):
    with pytest.raises(Exception) as caught:
        compile_offline(_scoped_hint, {}, dict(LENGTH=1, MODE=mode, HELPER=helper))
    cause = caught.value
    messages = []
    while cause is not None:
        messages.append(str(cause))
        cause = cause.__cause__
    assert "icache_preload is not supported inside SIMD or SIMT" in "\n".join(messages)


def test_aiv_limit():
    with pytest.raises(Exception, match="invalid ttadapter module|length must be in"):
        _lower(icache_writeback, {"Out": "*i32"}, dict(LENGTH=9, HELPER=False))


def _output():
    import torch
    import torch_npu  # noqa: F401
    return torch.empty(1, dtype=torch.int32, device="npu")


@pytest.mark.parametrize("length", [1, 8])
def test_compile(length):
    check_kernel_binary(icache_writeback.warmup(_output(), LENGTH=length, HELPER=True, grid=(1, )))


@pytest.mark.parametrize("length", [1, 8])
def test_run(length):
    import torch
    out = _output()
    icache_writeback[(1, )](out, LENGTH=length, HELPER=True)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), torch.tensor([42], dtype=torch.int32), rtol=0, atol=0)


@tla.jit
def _mixed_hint(CUBE: tl.constexpr, VECTOR: tl.constexpr, TOP: tl.constexpr):
    if TOP:
        tla.icache_preload(TOP)
    with tla.scope.cube():
        _hint(CUBE)
    with tla.scope.vector():
        tla.icache_preload(VECTOR)


@pytest.mark.parametrize("cube", [8, 9, 16])
def test_mixed_ir(cube):
    text = str(_lower(_mixed_hint, {}, dict(CUBE=cube, VECTOR=8, TOP=8)))
    assert text.count("hivm.hir.icache_preload") == 3
    assert f"hivm.hir.icache_preload {{length = {cube} : i32}}" in text
    assert "#hivm.func_core_type<MIX>" in text


@pytest.mark.parametrize("vector, top", [(9, 0), (8, 9)])
def test_mixed_limit(vector, top):
    with pytest.raises(Exception, match="invalid ttadapter module|length must be in"):
        _lower(_mixed_hint, {}, dict(CUBE=16, VECTOR=vector, TOP=top))
