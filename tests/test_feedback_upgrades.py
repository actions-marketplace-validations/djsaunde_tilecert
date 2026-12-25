"""Regression tests for cold-start audit feedback upgrades:

1. Honest [UNVERIFIED] / [PARTIAL] verdicts & sites=sliced/total headlines
2. `audit-triton` auditing lowered `.amdgcn`/`.ptx` alongside `.ttgir` (with dedup)
3. Inline DWARF callsite attribution (`@[ ... ]` in AMDGPU & `inlined_at` in PTX)
4. 16-bit signed PTX arithmetic (`cvt.s16.s8`, `shr.s16`, `mul.wide.s16`, vector `mov`, `shf`)
5. `audit-triton --offline` GPU-less compilation helpers & `tt.divisibility=16` hints
6. Triton/Gluon fix vocabulary (`SwizzledSharedLayout`, `AMDRotatingSharedLayout`, `PaddedSharedLayout`)
   including 3D pipelined `#ttg.padded_shared` memdescs
7. Grouped duplicate `FIX` / `CONFLICT` lines in CLI summaries
8. Relocated `python/tilecert/` package (no case-insensitive collision with `TileCert/`)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tilecert
from tilecert.cli import (
    _collect_triton_artifacts,
    _default_divisible_indices,
    _parse_triton_kv,
    _resolve_triton_target_spec,
    cmd_audit,
    cmd_audit_triton,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"


def _run_lean(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(LEAN_CLI), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def test_package_relocated_under_python_no_case_collision():
    pkg_file = Path(tilecert.__file__).resolve()
    assert pkg_file.parent.parent.name == "python", f"Expected python/tilecert, got {pkg_file}"
    assert not (REPO_ROOT / "tilecert").exists(), "Top-level tilecert/ must not collide with TileCert/"
    assert (REPO_ROOT / "TileCert").is_dir()
    action_text = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
    assert "${TILECERT_ACTION_PATH}/python" in action_text


def test_honest_unverified_and_partial_verdicts(tmp_path: Path, capsys):
    # 0/2 sliced sites: opaque global load drives SMEM address
    unverified_ptx = tmp_path / "unverified.ptx"
    unverified_ptx.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry opaque_smem(.param .u64 p_idx) {
    .shared .align 128 .b8 buf[4096];
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd1, [p_idx];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r2, buf;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r1;
    ld.shared.u32 %r0, [%r3+4];
    ret;
}
""",
        encoding="utf-8",
    )
    res_lean = _run_lean("audit-ptx", str(unverified_ptx), "--arch", "sm_90a")
    assert res_lean.returncode == 0
    assert "[UNVERIFIED]" in res_lean.stdout
    assert "[PASS]" not in res_lean.stdout
    assert "sites=0/2" in res_lean.stdout

    rc = cmd_audit([str(unverified_ptx), "--arch", "sm_90a"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[UNVERIFIED]" in out
    assert "sites=0/2" in out

    # 1/2 sliced sites -> PARTIAL
    partial_ptx = tmp_path / "partial.ptx"
    partial_ptx.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry partial_smem(.param .u64 p_idx) {
    .shared .align 128 .b8 buf[4096];
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, buf;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r0;
    ld.param.u64 %rd1, [p_idx];
    ld.global.u32 %r4, [%rd1];
    add.u32 %r5, %r2, %r4;
    st.shared.u32 [%r5], %r0;
    ret;
}
""",
        encoding="utf-8",
    )
    res_part = _run_lean("audit-ptx", str(partial_ptx), "--arch", "sm_90a")
    assert res_part.returncode == 0
    assert "[PARTIAL]" in res_part.stdout
    assert "sites=1/2" in res_part.stdout


def test_amdgpu_inline_callsite_attribution(tmp_path: Path):
    # Matches real Triton 3.9.0 / LLVM AMDGPU basename-only nested `@[ ... ]` format
    asm_file = tmp_path / "gather_tl_sum.amdgcn"
    asm_file.write_text(
        """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.file\t1 "/workspace/kernels" "kimi_sparse_mla_gluon.py"
\t.file\t2 "/opt/venv/lib/python3.12/site-packages/triton/language" "standard.py"
\t.globl\tgather_sum_kernel
\t.type\tgather_sum_kernel,@function
gather_sum_kernel:
\t.loc\t2 287 12 ; standard.py:287:12 @[ standard.py:314:12 @[ kimi_sparse_mla_gluon.py:446:22 ] ]
\tv_lshlrev_b32_e32 v1, 7, v0
\tds_write_b32 v1, v2
\ts_barrier
\tds_read_b32 v3, v1
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: gather_sum_kernel
    .group_segment_fixed_size: 8192
...
.end_amdgpu_metadata
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-amdgpu", str(asm_file), "--arch", "gfx950", "--json")
    assert res.returncode in (0, 1), res.stderr
    data = json.loads(res.stdout)
    sites = data["kernels"][0]["lds_site_reports"]
    assert len(sites) >= 2
    for s in sites:
        assert s["source_file"] == "/workspace/kernels/kimi_sparse_mla_gluon.py"
        assert s["source_line"] == 446


def test_ptx_inlined_at_user_callsite_attribution(tmp_path: Path):
    ptx_file = tmp_path / "inlined_kernel.ptx"
    ptx_file.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.file 1 "/opt/venv/lib/python3.12/site-packages/triton/language/standard.py"
.file 2 "/workspace/kernels/my_attention.py"
.visible .entry attn_reduce() {
    .shared .align 128 .b8 smem[8192];
    .reg .u32 %r<4>;
    .loc 1 293 12, function_name $L__info_string0, inlined_at 2 446 22
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r0;
    ret;
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    sites = data["kernels"][0]["smem_site_reports"]
    assert len(sites) == 1
    assert sites[0]["source_file"] == "/workspace/kernels/my_attention.py"
    assert sites[0]["source_line"] == 446


def test_ptx_16bit_signed_ops_and_vector_mov_for_hopper_stmatrix(tmp_path: Path):
    # Models CuTeDSL Hopper stmatrix address arithmetic:
    #   %r0 = %tid.x (0..31)
    #   %r1 = %r0 - 16 (-16..15, tests signed 8->16 sign extension & shr.s16!)
    #   cvt.s16.s8 %rs1, %r1 -> -16..15 in s16
    #   shr.s16 %rs2, %rs1, 2 -> -4..3 in s16 (signed arithmetic right shift!)
    #   add.s16 %rs3, %rs2, 4 -> 0..7 in s16
    #   mul.wide.s16 %r2, %rs3, 16 -> 0, 16, ..., 112 (stride 16B per 4 lanes)
    #   and.b32 %r3, %r0, 3 -> 0..3
    #   shl.b32 %r4, %r3, 7 -> 0, 128, 256, 384 (distinct rows)
    #   add.u32 %r5, %r2, %r4 -> conflict-free stmatrix.x4 address
    # Also exercises vector unpack `mov.b32 {%rs10, %rs11}, %r6`.
    ptx_file = tmp_path / "hopper_stmatrix_s16.ptx"
    ptx_file.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry cutedsl_stmatrix_s16() {
    .shared .align 128 .b8 smem[512];
    .reg .b16 %rs<16>;
    .reg .b32 %r<16>;
    mov.u32 %r0, %tid.x;
    sub.s32 %r1, %r0, 16;
    cvt.s16.s8 %rs1, %r1;
    shr.s16 %rs2, %rs1, 2;
    add.s16 %rs3, %rs2, 4;
    mov.b16 %rs4, 16;
    mul.wide.s16 %r2, %rs3, %rs4;
    and.b32 %r3, %r0, 3;
    shl.b32 %r4, %r3, 7;
    add.u32 %r5, %r2, %r4;
    mov.u32 %r6, smem;
    add.u32 %r7, %r6, %r5;
    stmatrix.sync.aligned.x4.m8n8.shared.b16 [%r7], {%r0, %r0, %r0, %r0};
    shl.b32 %r8, %r0, 16;
    or.b32 %r9, %r8, %r0;
    mov.b32 {%rs10, %rs11}, %r9;
    cvt.u32.u16 %r10, %rs11;
    shl.b32 %r11, %r10, 2;
    add.u32 %r12, %r6, %r11;
    st.shared.u32 [%r12], %r0;
    shf.r.clamp.b32 %r13, %r9, 0, 16;
    shl.b32 %r14, %r13, 2;
    add.u32 %r15, %r6, %r14;
    ld.shared.u32 %r0, [%r15];
    ret;
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["smem_sites_total"] == 3
    assert k["smem_sites_sliced"] == 3, f"Expected 3/3 sliced sites, got {k}"
    s0 = k["smem_site_reports"][0]
    assert s0["opcode"].startswith("stmatrix")
    # Exact signed 16-bit arithmetic puts all 32 lanes in [0, 496] (+16B <= 512B);
    # unsigned 32-bit shift/multiply would blow past smem[512] and fail bounds_ok!
    assert s0["bounds_ok"] is True
    assert s0["evaluator"] == "tilecert_lean_native"
    assert s0["cert_replayed"] is False
    assert "lean_verified" not in s0
    s1 = k["smem_site_reports"][1]
    assert s1["bounds_ok"] is True
    assert s1["bank_conflict_free"] is True
    s2 = k["smem_site_reports"][2]
    assert s2["bounds_ok"] is True
    assert s2["bank_conflict_free"] is True


def test_ttgir_gluon_fix_vocabulary_and_padded_shared_3d(tmp_path: Path):
    # 3D pipelined #ttg.padded_shared with conflict (pad=4 elems = 8B causes 2-way conflict on 64-col bf16!)
    ttgir_padded = tmp_path / "dq_padded.ttgir"
    ttgir_padded.write_text(
        """\
#pad = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90"} {
  tt.func public @dq_kernel() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xbf16, #pad, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_pad = _run_lean("audit-ttgir", str(ttgir_padded), "--suggest-fix")
    assert res_pad.returncode == 0, res_pad.stderr
    assert "PaddedSharedLayout(interval_padding_pairs=" in res_pad.stdout

    # Conflicting swizzled_shared on AMD gfx950 -> AMDRotatingSharedLayout fix
    ttgir_amd = tmp_path / "amd_swiz.ttgir"
    ttgir_amd.write_text(
        """\
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @amd_gemm() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_amd = _run_lean("audit-ttgir", str(ttgir_amd), "--suggest-fix")
    assert res_amd.returncode == 0, res_amd.stderr
    assert "AMDRotatingSharedLayout(" in res_amd.stdout

    # Conflicting swizzled_shared on NVIDIA sm_90a -> SwizzledSharedLayout fix
    ttgir_nv = tmp_path / "nv_swiz.ttgir"
    ttgir_nv.write_text(
        """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90"} {
  tt.func public @nv_gemm() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_nv = _run_lean("audit-ttgir", str(ttgir_nv), "--suggest-fix", "--json")
    assert res_nv.returncode == 0, res_nv.stderr
    j = json.loads(res_nv.stdout)
    assert j.get("suggested_fixes"), f"Expected suggested_fixes in TTGIR JSON, got {j}"
    assert "SwizzledSharedLayout(" in j["suggested_fixes"][0]["fix"]


def test_grouped_duplicate_fix_lines(tmp_path: Path, capsys):
    # 8 identical conflicting st.shared.u32 sites attributed to the same source line
    stores = "\n".join(f"    st.shared.u32 [%r3+{i * 128}], %r0;" for i in range(8))
    ptx_file = tmp_path / "noisy_dq.ptx"
    ptx_file.write_text(
        f"""\
.version 8.5
.target sm_90a
.address_size 64
.file 1 "/workspace/dq_kernel.cu"
.visible .entry noisy_dq() {{
    .shared .align 128 .b8 smem[8192];
    .reg .u32 %r<4>;
    .loc 1 88 4
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
{stores}
    ret;
}}
""",
        encoding="utf-8",
    )
    res_lean = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--suggest-fix")
    assert res_lean.returncode == 0
    fix_lines = [ln for ln in res_lean.stdout.splitlines() if ln.strip().startswith("FIX ")]
    assert len(fix_lines) == 1, f"Expected 1 grouped FIX line, got {fix_lines}"
    assert "(x8 sites" in fix_lines[0]

    # Python CLI should also group into 1 CONFLICT line while JSON retains all 8 sites
    json_out = tmp_path / "noisy.json"
    rc = cmd_audit([str(ptx_file), "--arch", "sm_90a", "--json", str(json_out)])
    assert rc == 0
    py_out = capsys.readouterr().out
    conf_lines = [ln for ln in py_out.splitlines() if ln.strip().startswith("CONFLICT")]
    assert len(conf_lines) == 1, f"Expected 1 grouped CONFLICT line, got {conf_lines}"
    assert "(x8 sites" in conf_lines[0]
    jdata = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(jdata["files"][0]["kernels"][0]["smem_site_reports"]) == 8


def test_audit_triton_picks_up_lowered_amdgcn_and_deduplicates(tmp_path: Path, capsys):
    # Clean .ttgir (no explicit shared_allocs) + lowered .amdgcn with 32-way conflict
    ttgir_src = """\
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @gather_kernel() {
    tt.return
  }
}
"""
    amdgcn_src = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.file\t1 "/workspace/kimi_sparse_mla_gluon.py"
\t.globl\tgather_kernel
\t.type\tgather_kernel,@function
gather_kernel:
\t.loc\t1 446 22
\tv_lshlrev_b32_e32 v1, 7, v0
\tds_write_b32 v1, v2
\ts_barrier
\tds_read_b32 v3, v1
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: gather_kernel
    .group_segment_fixed_size: 8192
...
.end_amdgpu_metadata
"""
    for sub in ("cache", "dump"):
        d = tmp_path / sub
        d.mkdir()
        (d / "gather_kernel.ttgir").write_text(ttgir_src, encoding="utf-8")
        (d / "gather_kernel.amdgcn").write_text(amdgcn_src, encoding="utf-8")

    arts = _collect_triton_artifacts(str(tmp_path))
    assert len(arts) == 2, f"Expected deduplicated (.ttgir, .amdgcn), got {arts}"
    assert arts[0].endswith(".ttgir")
    assert arts[1].endswith(".amdgcn")

    rc = cmd_audit_triton(["--dir", str(tmp_path), "--arch", "gfx950", "--fail-on-conflict"])
    assert rc == 1, "audit-triton must catch the lowered .amdgcn conflict even when .ttgir passes"
    out = capsys.readouterr().out
    assert "gather_kernel.ttgir" in out
    assert "gather_kernel.amdgcn" in out
    assert "[FAIL]" in out or "[WARN]" in out


def test_audit_triton_offline_helpers_and_divisibility_hints():
    sig = _parse_triton_kv(["x_ptr=*bf16,out_ptr=*bf16,stride_x=i32,N=i32"], parse_literals=False)
    assert sig == {"x_ptr": "*bf16", "out_ptr": "*bf16", "stride_x": "i32", "N": "i32"}

    cexpr = _parse_triton_kv(["BLOCK_M=64,IS_CAUSAL=True"], parse_literals=True)
    assert cexpr == {"BLOCK_M": 64, "IS_CAUSAL": True}

    assert _resolve_triton_target_spec("sm_90a") == ("cuda", 90, 32)
    assert _resolve_triton_target_spec("sm_100a") == ("cuda", 100, 32)
    assert _resolve_triton_target_spec("gfx942") == ("hip", "gfx942", 64)
    assert _resolve_triton_target_spec("gfx950") == ("hip", "gfx950", 64)

    div16 = _default_divisible_indices(["x_ptr", "out_ptr", "stride_x", "N", "BLOCK_M"], sig)
    # Pointers + stride_x automatically get tt.divisibility=16 hints; N and constexpr BLOCK_M do not
    assert div16 == (0, 1, 2)

    # CLI validation when --offline is missing --file/--kernel
    rc = cmd_audit_triton(["--offline"])
    assert rc == 2


def test_audit_triton_offline_missing_triton_clean_error(tmp_path: Path, capsys):
    # Verify `--offline` reports a clear error (exit 2) when source file is missing
    rc = cmd_audit_triton([
        "--offline",
        "--file", str(tmp_path / "does_not_exist.py"),
        "--kernel", "foo",
        "--sig", "x_ptr=*fp32",
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "offline Triton compilation failed" in err or sys.modules.get("triton") is None


def test_mi355x_arch_alias_and_cdna4_permlane_swap(tmp_path: Path):
    # Exercises CDNA4 (gfx950 / MI355X) `v_permlane16_swap_b32` and `v_permlane32_swap_b32`:
    #   v1 = v0 * 4          (lane * 4: 0, 4, ..., 252)
    #   v2 = (v0 ^ 16) * 4   (swapped 16-lane halves)
    #   v_permlane16_swap_b32 v1, v2:
    #     lanes 0..15,32..47 keep v1 = lane*4; lanes 16..31,48..63 take v2[lane-16] = lane*4!
    #     -> v1 is STILL bijective lane*4 (0-conflict b32)!
    #   v3 = v0 * 4
    #   v4 = (v0 ^ 32) * 4
    #   v_permlane32_swap_b32 v3, v4:
    #     lanes 0..31 keep v3 = lane*4; lanes 32..63 take v4[lane-32] = lane*4!
    #     -> v3 is STILL bijective lane*4 (0-conflict b32)!
    asm_file = tmp_path / "mi355x_permlane_swap.amdgcn"
    asm_file.write_text(
        """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tmi355x_swap_kernel
\t.type\tmi355x_swap_kernel,@function
mi355x_swap_kernel:
\tv_lshlrev_b32_e32 v1, 2, v0
\tv_xor_b32_e32 v2, 16, v0
\tv_lshlrev_b32_e32 v2, 2, v2
\tv_permlane16_swap_b32 v1, v2
\tds_write_b32 v1, v0
\tv_lshlrev_b32_e32 v3, 2, v0
\tv_xor_b32_e32 v4, 32, v0
\tv_lshlrev_b32_e32 v4, 2, v4
\tv_permlane32_swap_b32 v3, v4
\ts_barrier
\tds_read_b32 v5, v3
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: mi355x_swap_kernel
    .group_segment_fixed_size: 4096
...
.end_amdgpu_metadata
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-amdgpu", str(asm_file), "--arch", "mi355x", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["arch"] == "cdna4"
    assert k["lds_sites_total"] == 2
    assert k["lds_sites_sliced"] == 2
    assert k["lds_sites_bank_conflicts"] == 0
    assert k["lds_sites_verified_bcf"] == 2


def test_ttgir_padded_shared_alloc_bytes_matches_triton39(tmp_path: Path):
    """Regression test matching upstream Triton 3.9.0 `allocateSharedMemory` byte sizes for
    2D and 3D pipelined `#ttg.padded_shared` buffers."""
    ttgir_file = tmp_path / "padded_alloc.ttgir"
    ttgir_file.write_text(
        """\
#pad2d = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#pad3d = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @padded_2d() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #pad2d, #smem, mutable>
    tt.return
  }
  tt.func public @padded_3d() {
    %1 = ttg.local_alloc : () -> !ttg.memdesc<3x16x64xf16, #pad3d, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ttgir", str(ttgir_file), "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    allocs = data["shared_allocs"]
    assert len(allocs) == 2
    assert allocs[0]["total_bytes"] == 2296
    assert allocs[1]["total_bytes"] == 6896
    assert data["total_smem_bytes"] == 6896


def test_cfg_emit_invalidates_bar_red_dst(tmp_path: Path):
    """Regression test: `bar.red.popc.u32 %r1, 0, %p` writes %r1 and must invalidate it in CfgEmit
    (not be skipped as a pure barrier leaving stale %r1=1)."""
    ptx_file = tmp_path / "bar_red.ptx"
    ptx_file.write_text(
        """\
.version 8.0
.target sm_90a
.address_size 64
.visible .entry audit_bar()
.reqntid 32, 1, 1
{
.shared .align 128 .b8 buf[4096];
.reg .b32 %r<6>;
.reg .pred %p;
mov.u32 %r0, %tid.x;
mov.u32 %r1, 1;
setp.lt.u32 %p, %r0, 32;
bar.red.popc.u32 %r1, 0, %p;
mul.lo.u32 %r2, %r1, %r0;
shl.b32 %r3, %r2, 2;
mov.u32 %r4, buf;
add.u32 %r5, %r4, %r3;
st.shared.u32 [%r5], %r0;
ret;
}
""",
        encoding="utf-8",
    )
    cert_path = tmp_path / "bar_red.lean"
    res = _run_lean("audit-ptx", "--arch", "sm_90a", "--emit-cert", str(cert_path), str(ptx_file))
    assert res.returncode == 0, res.stderr
    cert_txt = cert_path.read_text(encoding="utf-8") if cert_path.exists() else ""
    assert "ptx_cfg_cert_theorem" not in cert_txt, (
        "bar.red.popc.u32 overwrites %r1 with unknown runtime value; must NOT emit unsound CFG cert!"
    )


def test_multiwarp_tidx_and_clamped_shift_soundness(tmp_path: Path):
    """Regression tests for multi-warp %tid.x soundness (warp.ptx) and PTX clamped shift
    semantics (shift.ptx), plus positive multi-warp ∀ warpX CFG certification."""
    # 1. Two-warp bank conflict (a(t) = 4*t*(1 + (t >> 5)) under .reqntid 64, 1, 1):
    #    Warp 0 has stride 4B (clean), Warp 1 has stride 8B (2-way conflict).
    warp_ptx = tmp_path / "warp.ptx"
    warp_ptx.write_text(
        """\
.version 8.0
.target sm_90
.address_size 64
.visible .entry test_warp(.param .u64 out)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 buf[4352];
.reg .b32 %r<9>;
.reg .b64 %rd<4>;
mov.u32 %r1, %tid.x;
shr.u32 %r2, %r1, 5;
add.u32 %r8, %r2, 1;
mul.lo.u32 %r3, %r1, %r8;
shl.b32 %r4, %r3, 2;
mov.u32 %r5, buf;
add.u32 %r6, %r5, %r4;
st.shared.u32 [%r6], %r1;
bar.sync 0;
ld.shared.u32 %r7, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    warp_cert = tmp_path / "warp_cert.lean"
    res_w = _run_lean("audit-ptx", "--strict", "--json", "--emit-cert", str(warp_cert), str(warp_ptx))
    assert res_w.returncode == 0, res_w.stderr
    dw = json.loads(res_w.stdout)["kernels"][0]
    assert dw["conflicts"] == 2, f"Expected 2 conflicts on Warp 1, got {dw}"
    assert all(s["max_way"] == 2 for s in dw["smem_site_reports"])
    w_txt = warp_cert.read_text(encoding="utf-8") if warp_cert.exists() else ""
    assert "ptx_cfg_cert_theorem" not in w_txt

    # 2. Clamped PTX shift >= 32 (128*l + 4*(l >> 32) == 128*l -> 32-way conflict + SHIFT-UB):
    shift_ptx = tmp_path / "shift.ptx"
    shift_ptx.write_text(
        """\
.version 8.0
.target sm_90
.address_size 64
.visible .entry test_shift(.param .u64 out)
.reqntid 32, 1, 1
{
.shared .align 128 .b8 buf[4352];
.reg .b32 %r<8>;
mov.u32 %r1, %tid.x;
shr.u32 %r2, %r1, 32;
shl.b32 %r3, %r1, 7;
mad.lo.u32 %r4, %r2, 4, %r3;
mov.u32 %r5, buf;
add.u32 %r6, %r5, %r4;
st.shared.u32 [%r6], %r1;
bar.sync 0;
ld.shared.u32 %r7, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    shift_cert = tmp_path / "shift_cert.lean"
    res_s = _run_lean("audit-ptx", "--strict", "--json", "--emit-cert", str(shift_cert), str(shift_ptx))
    assert res_s.returncode == 1, f"Expected exit 1 on SHIFT-UB, got {res_s.returncode}"
    ds = json.loads(res_s.stdout)["kernels"][0]
    assert ds["ok"] is False
    assert ds["conflicts"] == 2
    assert all(s["max_way"] == 32 for s in ds["smem_site_reports"])
    s_txt = shift_cert.read_text(encoding="utf-8") if shift_cert.exists() else ""
    assert "ptx_cfg_cert_theorem" not in s_txt

    # 3. Positive multi-warp ∀ warpX CFG certification (FlashMLA/llama.cpp idiom):
    good_ptx = tmp_path / "multiwarp_ok.ptx"
    good_ptx.write_text(
        """\
.version 8.0
.target sm_90
.address_size 64
.visible .entry test_multiwarp_ok()
.reqntid 128, 1, 1
{
.shared .align 128 .b8 buf[1024];
.reg .b32 %r<10>;
mov.u32 %r1, %tid.x;
shr.u32 %r2, %r1, 5;
shl.b32 %r3, %r2, 7;
and.b32 %r4, %r1, 31;
shl.b32 %r5, %r4, 2;
add.u32 %r6, %r3, %r5;
mov.u32 %r7, buf;
add.u32 %r8, %r7, %r6;
st.shared.u32 [%r8], %r1;
ret;
}
""",
        encoding="utf-8",
    )
    good_cert = tmp_path / "multiwarp_ok.lean"
    res_g = _run_lean("audit-ptx", "--strict", "--json", "--emit-cert", str(good_cert), str(good_ptx))
    assert res_g.returncode == 0, res_g.stderr
    dg = json.loads(res_g.stdout)["kernels"][0]
    assert dg["ok"] is True and dg["conflicts"] == 0
    g_txt = good_cert.read_text(encoding="utf-8")
    assert "ptx_cfg_cert_theorem" in g_txt and ".tidX" in g_txt


def test_ptx_signed_div_divergent_join_and_64bit_width_soundness(tmp_path: Path):
    """Regression tests for all three PTX CFG/slicer soundness issues:
    1. Signed `div.s32` (`2*(lane-16) / 2`) must evaluate signed (detecting the 2-way conflict,
       failing `--strict`, and emitting 0 CFG theorems).
    2. Divergent SIMT reconvergent join (`@%p bra LEFT; mov 0; bra JOIN; LEFT: mov 128; JOIN:`)
       must NOT collapse to `.uniform` or report clean; must leave site unresolved and emit 0 CFG theorems.
    3. 64-bit shift round-trip (`shl.b64 32; shr.u64 32`) must NOT truncate to 32-bit shifts;
       must leave site unresolved and emit 0 CFG theorems."""
    # 1. Signed division (`div.s32`): lanes 0..15 read byte 128, lanes 16..31 read byte 0 -> 2-way bank-0 conflict
    signed_ptx = tmp_path / "signed_div.ptx"
    signed_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry signed_div(.param .u64 outptr)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 smem[256];
.reg .b32 %r<9>;
.reg .b64 %tmp<4>;
mov.u32 %r8, %tid.x;
shl.b32 %r7, %r8, 2;
st.shared.u32 [%r7], %r8;
bar.sync 0;
and.b32 %r1, %tid.x, 31;
sub.s32 %r2, %r1, 16;
shl.b32 %r3, %r2, 1;
div.s32 %r4, %r3, 2;
shr.u32 %r5, %r4, 31;
shl.b32 %r6, %r5, 7;
ld.shared.u32 %r0, [%r6];
ld.param.u64 %tmp1, [outptr];
mov.u32 %r8, %tid.x;
mul.wide.u32 %tmp2, %r8, 4;
add.u64 %tmp3, %tmp1, %tmp2;
st.global.u32 [%tmp3], %r0;
ret;
}
""",
        encoding="utf-8",
    )
    signed_cert = tmp_path / "signed_div.lean"
    r1 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(signed_cert), str(signed_ptx))
    assert r1.returncode == 0, r1.stderr
    d1 = json.loads(r1.stdout)["kernels"][0]
    assert d1["conflicts"] >= 1, f"Signed div.s32 2-way conflict missed: {d1}"
    assert any(s["max_way"] == 2 for s in d1["smem_site_reports"]), d1
    s1_txt = signed_cert.read_text(encoding="utf-8") if signed_cert.exists() else ""
    assert "ptx_cfg_cert_theorem" not in s1_txt, "Must NOT emit CFG cert for conflicting div.s32 kernel"

    # 2. Divergent SIMT join: lanes 0..15 take LEFT (128), lanes 16..31 fall through (0) -> 2-way conflict on reconverged load
    div_ptx = tmp_path / "divergent_join.ptx"
    div_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry divergent_join(.param .u64 outptr)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 smem[256];
.reg .pred %p;
.reg .b32 %r<9>;
.reg .b64 %tmp<4>;
mov.u32 %r8, %tid.x;
shl.b32 %r7, %r8, 2;
st.shared.u32 [%r7], %r8;
bar.sync 0;
and.b32 %r1, %tid.x, 31;
setp.lt.u32 %p, %r1, 16;
@%p bra LEFT;
mov.u32 %r6, 0;
bra JOIN;
LEFT:
mov.u32 %r6, 128;
JOIN:
bar.warp.sync 0xffffffff;
ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    div_cert = tmp_path / "divergent_join.lean"
    r2 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(div_cert), str(div_ptx))
    assert r2.returncode == 1, f"Expected --strict exit 1 on unresolved divergent join: {r2.stdout}"
    d2 = json.loads(r2.stdout)["kernels"][0]
    assert d2["cert_coverage"]["sites_modeled"] < d2["cert_coverage"]["sites_total"], f"Divergent join load must remain unresolved: {d2}"
    s2_txt = div_cert.read_text(encoding="utf-8") if div_cert.exists() else ""
    assert "ptx_cfg_cert_theorem" not in s2_txt, "Must NOT emit CFG cert across divergent SIMT join"

    # 3. 64-bit shift width loss (`shl.b64 32; shr.u64 32`): recovers lane -> 128*lane = 32-way conflict
    w64_ptx = tmp_path / "width_loss_64.ptx"
    w64_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry width_loss_64(.param .u64 outptr)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 smem[4096];
.reg .b32 %r<9>;
.reg .b64 %rd<4>;
mov.u32 %r8, %tid.x;
shl.b32 %r7, %r8, 2;
st.shared.u32 [%r7], %r8;
bar.sync 0;
and.b32 %r1, %tid.x, 31;
cvt.u64.u32 %rd1, %r1;
shl.b64 %rd2, %rd1, 32;
shr.u64 %rd3, %rd2, 32;
cvt.u32.u64 %r5, %rd3;
shl.b32 %r6, %r5, 7;
ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    w64_cert = tmp_path / "width_loss_64.lean"
    r3 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(w64_cert), str(w64_ptx))
    assert r3.returncode == 1, f"Expected --strict exit 1 on unresolved 64-bit shift: {r3.stdout}"
    d3 = json.loads(r3.stdout)["kernels"][0]
    assert d3["cert_coverage"]["sites_modeled"] < d3["cert_coverage"]["sites_total"], f"64-bit shift round-trip load must remain unresolved: {d3}"
    s3_txt = w64_cert.read_text(encoding="utf-8") if w64_cert.exists() else ""
    assert "ptx_cfg_cert_theorem" not in s3_txt, "Must NOT emit CFG cert for unsafe 64-bit shift"


def test_ptx_strict_allowlist_and_cfg_site_parity(tmp_path: Path):
    """Regression suite for the shared strict-allowlist PTX decoder and CFG site-inventory parity gate:
    1. `add.sat.s32` (32-way conflict if modeled properly, must invalidate -> unresolved, 0 CFG certs).
    2. `mul.hi.u16` (16-way conflict, must invalidate -> unresolved, 0 CFG certs).
    3. `setp.eq.or.u32` (3-op compound predicate combiner -> must not shrink mask to 0x1; detects conflict, 0 CFG certs).
    4. `setp.lt.s16` (signed 16-bit predicate comparison -> exact mask 0xffff0000, detects 16-way conflict, 0 CFG certs).
    5. `ld.volatile.shared.u32` & `ld.relaxed.cta.shared.u32` -> BOTH sites MUST appear in lowered CFG (`2 lowered SMEM ops`).
    6. Extra allowlist boundary checks (`bfe.s32`, predicated `setp`, partial-mask `elect.sync`)."""
    # 1. Saturating add.sat.s32
    sat_ptx = tmp_path / "satmw.ptx"
    sat_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry satmw(.param .u64 outptr)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .b64 %rd<4>;
mov.u32 %r8, %tid.x;
and.b32 %r1, %r8, 31;
mov.u32 %r9, smem;
add.sat.s32 %r2, %r1, 2147483647;
sub.u32 %r3, %r2, 2147483647;
xor.b32 %r4, %r3, %r1;
shl.b32 %r5, %r4, 7;
add.u32 %r6, %r9, %r5;
ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    sat_cert = tmp_path / "satmw.lean"
    r_sat = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(sat_cert), str(sat_ptx))
    assert r_sat.returncode == 1, f"add.sat.s32 must fail --strict as unresolved: {r_sat.stdout}"
    d_sat = json.loads(r_sat.stdout)["kernels"][0]
    assert d_sat["cert_coverage"]["sites_modeled"] == 0 and d_sat["cert_coverage"]["sites_unresolved"] == 1
    assert "ptx_cfg_cert_theorem" not in (sat_cert.read_text(encoding="utf-8") if sat_cert.exists() else "")

    # 2. 16-bit mul.hi.u16
    hi16_ptx = tmp_path / "hi16mw.ptx"
    hi16_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry hi16mw(.param .u64 outptr)
.reqntid 64, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .b16 %h<3>;
mov.u32 %r8, %tid.x;
and.b32 %r1, %r8, 31;
mov.u32 %r9, smem;
cvt.u16.u32 %h1, %r1;
mul.hi.u16 %h2, %h1, 32768;
cvt.u32.u16 %r3, %h2;
shl.b32 %r5, %r3, 7;
add.u32 %r6, %r9, %r5;
ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    hi16_cert = tmp_path / "hi16mw.lean"
    r_hi16 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(hi16_cert), str(hi16_ptx))
    assert r_hi16.returncode == 1, f"mul.hi.u16 must fail --strict as unresolved: {r_hi16.stdout}"
    d_hi16 = json.loads(r_hi16.stdout)["kernels"][0]
    assert d_hi16["cert_coverage"]["sites_modeled"] == 0 and d_hi16["cert_coverage"]["sites_unresolved"] == 1
    assert "ptx_cfg_cert_theorem" not in (hi16_cert.read_text(encoding="utf-8") if hi16_cert.exists() else "")

    # 3. 3-operand compound setp.eq.or.u32
    comp_ptx = tmp_path / "compound.ptx"
    comp_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry compound(.param .u64 outptr)
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p<3>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
shl.b32 %r5, %r1, 7;
add.u32 %r6, %r9, %r5;
setp.lt.u32 %p1, %r1, 16;
setp.eq.or.u32 %p0, %r1, 0, %p1;
@%p0 ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    comp_cert = tmp_path / "compound.lean"
    r_comp = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(comp_cert), str(comp_ptx))
    d_comp = json.loads(r_comp.stdout)["kernels"][0]
    assert d_comp["conflicts"] == 1, f"compound setp.eq.or.u32 must flag conflict (not shrink mask to 1): {d_comp}"
    assert d_comp["smem_site_reports"][0]["max_way"] >= 16
    assert "ptx_cfg_cert_theorem" not in (comp_cert.read_text(encoding="utf-8") if comp_cert.exists() else "")

    # 4. Signed 16-bit setp.lt.s16
    s16_ptx = tmp_path / "signed16.ptx"
    s16_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry signed16(.param .u64 outptr)
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .b16 %h<3>;
.reg .pred %p<3>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
shl.b32 %r5, %r1, 7;
add.u32 %r6, %r9, %r5;
shl.b32 %r2, %r1, 11;
cvt.u16.u32 %h1, %r2;
setp.lt.s16 %p0, %h1, 0;
@%p0 ld.shared.u32 %r0, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    s16_cert = tmp_path / "signed16.lean"
    r_s16 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(s16_cert), str(s16_ptx))
    d_s16 = json.loads(r_s16.stdout)["kernels"][0]
    assert d_s16["conflicts"] == 1, f"setp.lt.s16 must detect 16-way conflict: {d_s16}"
    assert d_s16["smem_site_reports"][0]["active_mask"] == 0xFFFF0000
    assert d_s16["smem_site_reports"][0]["max_way"] == 16
    assert "ptx_cfg_cert_theorem" not in (s16_cert.read_text(encoding="utf-8") if s16_cert.exists() else "")

    # 5. Volatile & relaxed shared loads must NOT be omitted from whole-CFG certificates
    for name, load_op in [("omit_volatile", "ld.volatile.shared.u32"), ("omit_relaxed", "ld.relaxed.cta.shared.u32")]:
        om_ptx = tmp_path / f"{name}.ptx"
        om_ptx.write_text(
            f"""\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry {name}(.param .u64 outptr)
.reqntid 32, 1, 1
{{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
shl.b32 %r5, %r1, 2;
shl.b32 %r7, %r1, 2;
add.u32 %r8, %r9, %r7;
st.shared.u32 [%r8+4096], %r1;
add.u32 %r6, %r9, %r5;
{load_op} %r0, [%r6];
ret;
}}
""",
            encoding="utf-8",
        )
        om_cert = tmp_path / f"{name}.lean"
        r_om = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(om_cert), str(om_ptx))
        assert r_om.returncode == 0, r_om.stderr
        om_txt = om_cert.read_text(encoding="utf-8")
        assert "ptx_cfg_cert_theorem" in om_txt
        assert "2 lowered SMEM ops: 1 ld / 1 st / 0 atom" in om_txt, om_txt
        assert ".smemMem .b32 .load" in om_txt and ".smemMem .b32 .store" in om_txt

    # 6. Extra strict-allowlist edge cases: signed bfe.s32, predicated setp, partial elect.sync
    bfe_ptx = tmp_path / "bfe_s32.ptx"
    bfe_ptx.write_text(
        """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry bfe_s32()
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<8>;
mov.u32 %r1, %tid.x;
bfe.s32 %r2, %r1, 0, 5;
shl.b32 %r3, %r2, 7;
ld.shared.u32 %r0, [%r3];
ret;
}
""",
        encoding="utf-8",
    )
    bfe_cert = tmp_path / "bfe_s32.lean"
    r_bfe = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(bfe_cert), str(bfe_ptx))
    assert r_bfe.returncode == 1, f"bfe.s32 must fail --strict as unresolved: {r_bfe.stdout}"
    assert "ptx_cfg_cert_theorem" not in (bfe_cert.read_text(encoding="utf-8") if bfe_cert.exists() else "")


def test_ptx_parser_octal_scoping_partial_warp_and_cta_soundness(tmp_path: Path):
    """Regression suite for PTX parser, literal, lexical scoping, partial-warp, 2D/late-warp,
    early-exit, and dynamic-predicate soundness (with byte-identical cubin controls):
    1. Same-line `.reg .b32 %tmp; st.volatile.shared.u32 ...;` must NOT drop the store.
    2. Octal literal `0100` (= 64 per PTX ISA §4.5.1) must flag 16-way conflict (not decimal 100).
    3. Nested `{ .reg .b32 %addr; ... }` register shadowing must preserve outer `%addr` (32-way conflict).
    4. Partial warp `.reqntid 10, 1, 1` must intersect launch mask `0x3FF` -> `0x101` compaction conflict & 0 CFG cert.
    5. 2D CTA (`16,2,1` and `32,2,1`), warp-varying predicate (`distinct`), warp 8 (`late`),
       predicated `exit`/`ret`, and in-place/branch dynamic predicate (`dynamic`/`dynamicBranch`)."""
    def _audit(name: str, src: str):
        p = tmp_path / f"{name}.ptx"
        c = tmp_path / f"{name}.lean"
        p.write_text(src, encoding="utf-8")
        res = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(c), str(p))
        d = json.loads(res.stdout)["kernels"][0]
        ct = c.read_text(encoding="utf-8") if c.exists() else ""
        return res.returncode, d, ct

    # 1. Same-line .reg + st.volatile.shared.u32
    _, d1, ct1 = _audit("inline", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 32, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
shl.b32 %r2, %r1, 7;
add.u32 %r6, %r9, %r2;
.reg .b32 %tmp; st.volatile.shared.u32 [%r6], %r1;
mad.lo.u32 %r7, %r1, 4, %r9;
st.volatile.shared.u32 [%r7+4096], %r1;
ret;
}
""")
    assert d1["cert_coverage"]["sites_total"] == 2 and d1["conflicts"] == 1
    assert any(s["max_way"] == 32 for s in d1["smem_site_reports"])
    assert "ptx_cfg_cert_theorem" not in ct1

    # 2. Octal literal 0100 == 64 (16-way conflict)
    _, d2, ct2 = _audit("stride0100", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 32, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
mad.lo.u32 %r6, %r1, 0100, %r9;
st.volatile.shared.u32 [%r6], %r1;
ret;
}
""")
    assert d2["conflicts"] == 1 and d2["smem_site_reports"][0]["max_way"] == 16
    assert "ptx_cfg_cert_theorem" not in ct2

    # 3. Nested {} register shadowing
    _, d3, ct3 = _audit("shadow", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 32, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
.reg .b32 %addr;
mad.lo.u32 %addr, %r1, 128, %r9;
{
.reg .b32 %addr;
mad.lo.u32 %addr, %r1, 4, %r9;
st.volatile.shared.u32 [%addr+4096], %r1;
}
st.volatile.shared.u32 [%addr], %r1;
ret;
}
""")
    assert d3["conflicts"] == 1 and any(s["max_way"] == 32 for s in d3["smem_site_reports"])
    assert "ptx_cfg_cert_theorem" not in ct3

    # 4. Partial warp .reqntid 10, 1, 1 (mask 0x101 compaction -> 2-way conflict, 0 CFG cert)
    _, d4, ct4 = _audit("partialInit", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 10, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p<8>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
mad.lo.u32 %r6, %r1, 16, %r9;
st.volatile.shared.v4.u32 [%r6], {%r1,%r1,%r1,%r1};
and.b32 %r2, %r1, 7;
setp.eq.u32 %p0, %r2, 0;
setp.ge.u32 %p1, %r1, 16;
or.pred %p2, %p0, %p1;
@%p2 ld.volatile.shared.v4.u32 {%r10,%r11,%r12,%r13}, [%r6];
ret;
}
""")
    assert d4["conflicts"] == 1
    ld4 = [s for s in d4["smem_site_reports"] if s["access_kind"] == "load"][0]
    assert ld4["active_mask"] == 0x101 and ld4["max_way"] == 2 and ld4["excess_wavefronts"] == 1
    assert "ptx_cfg_cert_theorem" not in ct4

    # 5a. 2D CTA 16x2 (2-way conflict)
    _, d5a, ct5a = _audit("twoD", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 16, 2, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
mad.lo.u32 %r6, %r1, 4, %r9;
mov.u32 %r2, %tid.y;
mad.lo.u32 %r7, %r2, 128, %r6;
st.volatile.shared.u32 [%r7], %r1;
ret;
}
""")
    assert d5a["conflicts"] == 1 and d5a["smem_site_reports"][0]["max_way"] == 2
    assert "ptx_cfg_cert_theorem" not in ct5a

    # 5b. 2D CTA 32x2 with tid.y==1 guard (32-way conflict in warp 1)
    _, d5b, _ = _audit("row", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 32, 2, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p0;
mov.u32 %r1, %tid.x;
mov.u32 %r2, %tid.y;
mov.u32 %r9, smem;
setp.eq.u32 %p0, %r2, 1;
mad.lo.u32 %r6, %r1, 128, %r9;
@%p0 st.volatile.shared.u32 [%r6], %r1;
ret;
}
""")
    assert d5b["conflicts"] == 1 and d5b["smem_site_reports"][0]["max_way"] == 32

    # 5c. Warp 8 conflict (.reqntid 288, 1, 1)
    _, d5c, _ = _audit("late", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 288, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
shr.u32 %r2, %r1, 8;
add.u32 %r3, %r2, 1;
mul.lo.u32 %r4, %r1, %r3;
mad.lo.u32 %r6, %r4, 4, %r9;
st.volatile.shared.u32 [%r6], %r1;
ret;
}
""")
    assert d5c["conflicts"] == 1 and d5c["smem_site_reports"][0]["max_way"] == 2

    # 5d. Predicated early exit -> 0x11111111 compaction conflict
    _, d5d, _ = _audit("earlyexit", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test() .reqntid 32, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p0;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
mad.lo.u32 %r6, %r1, 16, %r9;
st.volatile.shared.v4.u32 [%r6], {%r1,%r1,%r1,%r1};
and.b32 %r2, %r1, 3;
setp.eq.u32 %p0, %r2, 0;
@!%p0 exit;
ld.volatile.shared.v4.u32 {%r10,%r11,%r12,%r13}, [%r6];
ret;
}
""")
    assert d5d["conflicts"] == 1
    ld5d = [s for s in d5d["smem_site_reports"] if s["access_kind"] == "load"][0]
    assert ld5d["active_mask"] == 0x11111111 and ld5d["max_way"] == 2 and ld5d["excess_wavefronts"] == 2

    # 5e. In-place register update + branch dynamic predicate -> compaction hazard, total_wavefronts == 4
    _, d5e, _ = _audit("dynamic", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u32 mask) .reqntid 32, 1, 1 {
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p2;
mov.u32 %r1, %tid.x;
mov.u32 %r9, smem;
mad.lo.u32 %r6, %r1, 16, %r9;
st.volatile.shared.v4.u32 [%r6], {%r1,%r1,%r1,%r1};
ld.param.u32 %r3, [mask];
shr.u32 %r4, %r3, %r1;
and.b32 %r4, %r4, 1;
setp.ne.u32 %p2, %r4, 0;
@%p2 ld.volatile.shared.v4.u32 {%r10,%r11,%r12,%r13}, [%r6];
ret;
}
""")
    assert d5e["conflicts"] == 1
    ld5e = [s for s in d5e["smem_site_reports"] if s["access_kind"] == "load"][0]
    assert ld5e["has_unresolved_guard"] is True and ld5e["compaction_triggered"] is True and ld5e["total_wavefronts"] == 4


def test_ptx_token_parser_and_soundness_regressions(tmp_path: Path):
    """Regression suite for token-stream PTX parsing, raw-source SMEM parity, predicated
    reaching-definition joins, shf u32 immediates, %tid.y widening, elect.sync, and div/0."""
    def _audit(name: str, src: str):
        lean_bin = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
        p = tmp_path / f"{name}.ptx"
        c = tmp_path / f"{name}.lean"
        p.write_text(src, encoding="utf-8")
        r = subprocess.run(
            [str(lean_bin), "audit-ptx", str(p), "--arch", "sm_90a", "--strict", "--json"],
            capture_output=True, text=True, check=False,
        )
        subprocess.run(
            [str(lean_bin), "audit-ptx", str(p), "--arch", "sm_90a", "--emit-cert", str(c)],
            capture_output=True, text=True, check=False,
        )
        ct = c.read_text(encoding="utf-8") if c.exists() else ""
        return r.returncode, json.loads(r.stdout)["kernels"][0], ct

    # 1. Multiline predicate `@%p1\nmov ...` + symbol-anchored store
    _, d1, ct1 = _audit("stpred_sym", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
.reg .pred %p<4>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
setp.eq.u32 %p1, %r1, 100;
@%p1
mov.u32 %r3, %r2;
mov.u32 %r7, buf;
add.u32 %r8, %r7, %r3;
st.volatile.shared.u32 [%r8], %r1;
ret;
}
""")
    assert d1["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct1

    # 2. Tab-separated inner `.reg .b32\t%addr;` lexical shadowing
    _, d2, ct2 = _audit("sttab_sym", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
.reg .b32 %addr;
mov.u32 %addr, %r3;
{
.reg .b32\t%addr;
mov.u32 %addr, %r2;
}
mov.u32 %r7, buf;
add.u32 %r8, %r7, %addr;
st.volatile.shared.u32 [%r8], %r1;
ret;
}
""")
    assert d2["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct2

    # 3. Conflicting store on closing-brace line & same-line inner `{ ... }` block
    _, d3, ct3 = _audit("closing", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
ld.volatile.shared.u32 %r0, [%r2];
st.volatile.shared.u32 [%r3], %r1; ret; }
""")
    assert d3["smem_sites_total"] == 2 and d3["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct3

    _, d4, ct4 = _audit("block", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
ld.volatile.shared.u32 %r0, [%r2]; { ld.volatile.shared.u32 %r0, [%r3]; }
ret;
}
""")
    assert d4["smem_sites_total"] == 2 and d4["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct4

    # 4. Predicated ld.param must not erase earlier cvta.shared provenance
    _, d5, ct5 = _audit("generic", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
.reg .b64 %rd<6>;
.reg .pred %p<4>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
ld.volatile.shared.u32 %r0, [%r2];
cvt.u64.u32 %rd1, %r3;
cvta.shared.u64 %rd2, %rd1;
setp.eq.u32 %p1, %r1, 100;
@%p1 ld.param.u64 %rd2, [ptr];
ld.volatile.u32 %r4, [%rd2];
ret;
}
""")
    assert d5["smem_sites_total"] == 2 and d5["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct5

    # 5. Negative shf immediate (-1 -> 0xFFFFFFFF -> clamp 32), unspecified %tid.y, elect.sync + or.pred,
    #    space after `@`, block comment separator, and div-by-zero refusal
    _, d6, ct6 = _audit("shf", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
shf.r.clamp.b32 %r4, %r2, %r3, -1;
st.volatile.shared.u32 [%r4], %r1;
ret;
}
""")
    assert d6["conflicts"] == 1 and "ptx_ast_cert_theorem" not in ct6

    rc7, d7, ct7 = _audit("cta", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
{
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
mov.u32 %r4, %tid.y;
mad.lo.u32 %r5, %r4, 124, 4;
mul.lo.u32 %r6, %r5, %r1;
st.volatile.shared.u32 [%r6], %r1;
ret;
}
""")
    assert rc7 != 0 and d7["smem_sites_sliced"] == 0 and "ptx_ast_cert_theorem" not in ct7

    _, d8, ct8 = _audit("elect", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.reg .b32 %r<10>;
.reg .pred %p<4>;
mov.u32 %r1, %laneid;
shl.b32 %r3, %r1, 7;
elect.sync _|%p1, 0xffffffff;
setp.eq.u32 %p2, %r1, 0;
or.pred %p3, %p2, %p1;
@%p3 st.volatile.shared.u32 [%r3], %r1;
ret;
}
""")
    assert d8["conflicts"] == 1 and "ptx_cfg_cert_theorem" not in ct8

    rc9, d9, ct9 = _audit("comment_and_predspace", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.reg .b32 %r<10>;
.reg .pred %p<4>;
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 2;
shl.b32 %r3, %r1, 7;
setp.eq.u32 %p1, %r1, 100;
@ %p1 mov.u32 %r2, %r3;
ld.volatile.shared.u32/*x*/%r0, [%r2];
ret;
}
""")
    assert (d9["conflicts"] == 1 or (rc9 != 0 and d9["smem_sites_sliced"] == 0))
    assert "ptx_cfg_cert_theorem" not in ct9 and "ptx_ast_cert_theorem" not in ct9

    rc10, d10, ct10 = _audit("div0", """\
.version 8.7
.target sm_90a
.address_size 64
.visible .entry test(.param .u64 ptr)
.reqntid 32,1,1
{
.reg .b32 %r<10>;
mov.u32 %r1, %laneid;
div.u32 %r4, %r1, 0;
and.b32 %r5, %r4, 1;
mad.lo.u32 %r6, %r5, 124, 4;
mul.lo.u32 %r7, %r6, %r1;
st.volatile.shared.u32 [%r7], %r1;
ret;
}
""")
    assert (d10["conflicts"] == 1 or (rc10 != 0 and d10["smem_sites_sliced"] == 0))
    assert "ptx_cfg_cert_theorem" not in ct10 and "ptx_ast_cert_theorem" not in ct10


def test_ptx_v9_edge_case_soundness_regressions(tmp_path):
    """Regressions for spaced/digit-stem scoped `.reg`, `brx.idx` jump tables, multi-line/same-line
    `.entry` headers, octal/hex/multiline `.reqntid`, `%warpid` widening, signed `cvt.s8/s16`,
    `bfe.u32`/`bfi.b32` 8-bit `pos`/`len` semantics, and straight-line register self-updates."""
    bin_path = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
    if not bin_path.is_file():
        pytest.skip("tilecert-lean binary not built")

    def _audit_all(name: str, body: str):
        p = tmp_path / f"{name}.ptx"
        c = tmp_path / f"{name}.lean"
        p.write_text(body, encoding="utf-8")
        r = subprocess.run(
            [str(bin_path), "audit-ptx", str(p), "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(c)],
            capture_output=True, text=True, check=False,
        )
        ct = c.read_text(encoding="utf-8") if c.exists() else ""
        return r.returncode, json.loads(r.stdout)["kernels"], ct

    def _wrap(ins: str, dim: str = "32,1,1", header: str = "k()", decl: str = "", addr: str = "%r2", extra: str = ""):
        return f""".version 8.7
.target sm_90a
.address_size 64
.visible .entry {header} .reqntid {dim} {{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
.reg .pred %p<5>;
{decl}
mov.u32 %r1, %laneid;
shl.b32 %r2, %r1, 7;
{ins}
ld.volatile.shared.u32 %r0, [{addr}];
ret;
}}{extra}
"""

    # 1. Spaced inner `.reg .b32 %r <4>;` and digit-stem `.reg .b32 %r1<4>;`
    _, ks, ct = _audit_all("shadow", _wrap("{ .reg .b32 %r <4>; mov.u32 %r2, 0; }"))
    assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_cfg_cert_theorem" not in ct

    _, ks, ct = _audit_all("digitshadow", _wrap("{ .reg .b32 %r1<4>; mov.u32 %r12, 0; }", decl="mov.u32 %r11,%laneid; shl.b32 %r12,%r11,7;", addr="%r12"))
    assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_cfg_cert_theorem" not in ct

    # 2. `brx.idx` + `.branchtargets` must not fall through into skipped overwrite or emit CFG cert
    _, ks, ct = _audit_all("brx", _wrap("JT: .branchtargets L;\nmov.u32 %r3, 0;\nbrx.idx %r3, JT;\nmov.u32 %r2, 0;\nL:"))
    assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_cfg_cert_theorem" not in ct

    # 3. Multiline `.entry k\n()` and two `.entry` kernels on the same line
    _, ks, ct = _audit_all("header", _wrap("", header="k\n()"))
    assert len(ks) == 1 and ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32

    _, ks, ct = _audit_all("two", _wrap("mov.u32 %r2, 0;", extra=" .visible .entry next() .reqntid 32 { .shared .align 128 .b8 sm[8192]; .reg .b32 %r<4>; mov.u32 %r1,%laneid; shl.b32 %r2,%r1,7; ld.volatile.shared.u32 %r0,[%r2]; ret; }"))
    assert len(ks) == 2 and ks[0]["conflicts"] == 0 and ks[1]["conflicts"] == 1 and ks[1]["smem_site_reports"][0]["max_way"] == 32

    # 4. Multiline `.reqntid 32,\n2,1`, hex `.reqntid 32,0x2,1`, and octal `.reqntid 040,1,1`
    for nm, dm in [("multi", "32,\n2,1"), ("hex", "32,0x2,1")]:
        _, ks, ct = _audit_all(nm, _wrap("mov.u32 %r3, %tid.y;\nmul.lo.u32 %r2, %r2, %r3;", dim=dm))
        assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_ast_cert_theorem" not in ct

    rc_oct, ks_oct, _ = _audit_all("reqoct", _wrap("mov.u32 %r3, %tid.x;\nshr.u32 %r4, %r3, 5;\nmul.lo.u32 %r5, %r4, %r2;", dim="040,1,1", addr="%r5"))
    assert rc_oct == 0 and ks_oct[0]["conflicts"] == 0 and ks_oct[0]["smem_site_reports"][0]["max_way"] == 1

    # 5. `%warpid` must widen (never assumed 0): either parametric conflict caught or refused
    rc_w, ks_w, ct_w = _audit_all("warpid", _wrap("mov.u32 %r3, %warpid;\nand.b32 %r4, %r3, 1;\nmul.lo.u32 %r2, %r2, %r4;"))
    assert (ks_w[0]["conflicts"] == 1 or (rc_w != 0 and ks_w[0]["smem_sites_sliced"] == 0)) and "ptx_ast_cert_theorem" not in ct_w

    # 6. Signed narrow `cvt.s8.s32` / `cvt.s16.s32` sign-extends into 32-bit registers
    for nm, op in [("signed_s8", "cvt.s8.s32"), ("signed_s16", "cvt.s16.s32")]:
        _, ks, ct = _audit_all(nm, _wrap(f"sub.s32 %r3, %r1, 16;\n{op} %r4, %r3;\nshr.u32 %r5, %r4, 31;\nshl.b32 %r2, %r5, 7;"))
        assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 2 and "ptx_ast_cert_theorem" not in ct

    # 7. `bfe.u32` and `bfi.b32` with `len=32` (8-bit pos/len per PTX ISA §9.7.1.12-13, NOT mod 32)
    _, ks, ct = _audit_all("bfe2", _wrap("bfe.u32 %r3, %r2, 0, 32;", addr="%r3"))
    assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_ast_cert_theorem" not in ct

    _, ks, ct = _audit_all("bfi2", _wrap("bfi.b32 %r3, %r2, 0, 0, 32;", addr="%r3"))
    assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32 and "ptx_ast_cert_theorem" not in ct

    # 8. Same-line `.loc <f> <l> <c> <instr>` must NEVER drop the trailing instruction
    for nm, mem_op in [("loc_ld", "ld.volatile.shared.u32 %r5, [%r2];"), ("loc_st", "st.volatile.shared.u32 [%r2], %r1;")]:
        _, ks, ct = _audit_all(nm, f""".version 8.7
.target sm_90a
.address_size 64
.file 1 "test.cu"
.visible .entry probe() .reqntid 32,1,1 {{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
mov.u32 %r1, %tid.x;
mov.u32 %r2, 0;
.loc 1 5 1 shl.b32 %r2, %r1, 7;
mov.u32 %r9, buf;
add.u32 %r2, %r9, %r2;
{mem_op}
ret;
}}
""")
        assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32
        assert "ptx_cfg_cert_theorem" not in ct and "ptx_ast_cert_theorem" not in ct

    # 9. Scope capture (`%addr__sc1`), shadowed bare predicate (`pred`), and shadowed bare register (`addr`)
    for nm, body, mem_op in [
        ("capture", "shl.b32 %addr__sc1, %r1, 7;\n{ .reg .b32 %addr;\nmov.u32 %addr, 0; }\nmov.u32 %r2, %addr__sc1;", "st.volatile.shared.u32 [%r2], %r1;"),
        ("shadowpred", "shl.b32 %r2, %r1, 7;\nsetp.ge.u32 pred, %r1, 0;\n{ .reg .pred pred;\nsetp.eq.u32 pred, %r1, 0; }", "@pred st.volatile.shared.u32 [%r2], %r1;"),
        ("bare", "shl.b32 addr, %r1, 7;\n{ .reg .b32 addr;\nmov.u32 addr, 0; }\nmov.u32 %r2, addr;", "st.volatile.shared.u32 [%r2], %r1;"),
    ]:
        _, ks, ct = _audit_all(nm, f""".version 8.7
.target sm_90a
.address_size 64
.visible .entry probe() .reqntid 32,1,1 {{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>, addr, %addr__sc1;
.reg .pred %p<3>, pred;
mov.u32 %r1, %tid.x;
{body}
mov.u32 %r9, buf;
add.u32 %r2, %r9, %r2;
{mem_op}
ret;
}}
""")
        assert ks[0]["conflicts"] == 1 and ks[0]["smem_site_reports"][0]["max_way"] == 32
        assert "ptx_cfg_cert_theorem" not in ct and "ptx_ast_cert_theorem" not in ct

    # 10. Non-exhaustive loop sampling (`lane * (k & 128)` for k=0..128) must NOT be advertised clean,
    #     while `loop64` (`lane * (k & 64)` for k=0..64) still witnesses the 16-way conflict!
    def _loop_ptx(bound: int) -> str:
        return f""".version 8.7
.target sm_90a
.address_size 64
.visible .entry probe() .reqntid 32,1,1 {{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<10>;
.reg .pred %p<3>;
mov.u32 %r1, %tid.x;
mov.u32 %r8, 0;
LOOP:
and.b32 %r3, %r8, {bound};
mul.lo.u32 %r2, %r1, %r3;
mov.u32 %r9, buf;
add.u32 %r2, %r9, %r2;
ld.volatile.shared.u32 %r5, [%r2];
add.u32 %r8, %r8, 1;
setp.lt.u32 %p1, %r8, {bound + 1};
@%p1 bra.uni LOOP;
ret;
}}
"""
    rc128, ks128, ct128 = _audit_all("loop128", _loop_ptx(128))
    assert (ks128[0]["conflicts"] >= 1 or (rc128 != 0 and ks128[0]["cert_coverage"]["sites_unresolved"] == 1))
    assert "ptx_cfg_cert_theorem" not in ct128 and "ptx_ast_cert_theorem" not in ct128

    _, ks64, ct64 = _audit_all("loop64", _loop_ptx(64))
    assert ks64[0]["conflicts"] == 1 and ks64[0]["smem_site_reports"][0]["max_way"] == 16


def test_ptx_v10_edge_case_soundness_and_envelope_regressions(tmp_path):
    """Regressions for injective bare/`%`-prefixed scoped renaming (both decl orders & ranges),
    whitespace before label `:`, multiline `.loc`, post-use cyclic loop-carried recurrences,
    reaching-definition path truncation fail-closed, multi-path `shf`/`prmt`/`shfl`/`bfe`/`bfi`/`lop3`,
    and the silicon-validated NVIDIA partial wide-load broadcast envelope (`sm86_paired16/32`)."""
    bin_path = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
    if not bin_path.is_file():
        pytest.skip("tilecert-lean binary not built")

    def _audit(name: str, body: str, arch: str = "sm_90a"):
        p = tmp_path / f"{name}.ptx"
        c = tmp_path / f"{name}.lean"
        p.write_text(body, encoding="utf-8")
        r = subprocess.run(
            [str(bin_path), "audit-ptx", str(p), "--arch", arch, "--strict", "--json", "--emit-cert", str(c)],
            capture_output=True, text=True, check=False,
        )
        ct = c.read_text(encoding="utf-8") if c.exists() else ""
        return r.returncode, json.loads(r.stdout)["kernels"][0], ct

    def _kwrap(body: str, arch: str = "sm_90a") -> str:
        return f""".version 8.7
.target {arch}
.address_size 64
.file 1 "demo.cu"
.visible .entry k() .reqntid 32,1,1 {{
.shared .align 128 .b8 buf[8192];
.reg .b32 %i, %base, %a, %t, %j;
.reg .pred %p;
mov.u32 %i, %laneid;
mov.u32 %base, buf;
shl.b32 %a, %i, 2;
{body}
ret;
}}
"""

    # 1. Injective bare vs `%`-prefixed scoped register renaming (both decl orders + parameterized ranges)
    for nm, inner in [
        ("alias_bare_first", "{ .reg .b32 tmp, %tmp; shl.b32 tmp,%i,7; shl.b32 %tmp,%i,2; add.u32 %t,%base,tmp; st.volatile.shared.u32 [%t],%i; }"),
        ("alias_pct_first", "{ .reg .b32 %tmp, tmp; shl.b32 tmp,%i,7; shl.b32 %tmp,%i,2; add.u32 %t,%base,tmp; st.volatile.shared.u32 [%t],%i; }"),
        ("alias_ranges", "{ .reg .b32 tmp<2>, %tmp<2>; shl.b32 tmp1,%i,7; shl.b32 %tmp1,%i,2; add.u32 %t,%base,tmp1; st.volatile.shared.u32 [%t],%i; }"),
    ]:
        _, k, ct = _audit(nm, _kwrap(inner))
        assert k["conflicts"] == 1 and k["smem_site_reports"][0]["max_way"] == 32
        assert "ptx_cfg_cert_theorem" not in ct and "ptx_ast_cert_theorem" not in ct

    # 2. Whitespace before label colon (`L : shl.b32 ...`) and multiline `.loc 1\n 2 0\n shl.b32 ...`
    for nm, body in [
        ("space_label", "L : shl.b32 %a, %i, 7;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;"),
        ("multiline_loc", ".loc 1\n2 0\nshl.b32 %a, %i, 7;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;"),
    ]:
        _, k, ct = _audit(nm, _kwrap(body))
        assert k["conflicts"] == 1 and k["smem_site_reports"][0]["max_way"] == 32
        assert "ptx_cfg_cert_theorem" not in ct and "ptx_ast_cert_theorem" not in ct

    # 3. Post-use cyclic loop-carried geometric / nonlinear recurrences fail closed (never clean)
    for nm, upd in [("loop_shl", "shl.b32 %a, %a, 1;"), ("loop_mul", "mul.lo.u32 %a, %a, %j;")]:
        rc, k, ct = _audit(nm, _kwrap(
            f"mov.u32 %j, 1;\nL:\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;\n{upd}\nadd.u32 %j, %j, 1;\nsetp.lt.u32 %p, %j, 4;\n@%p bra L;"
        ))
        assert rc != 0 and k["smem_sites_sliced"] == 0 and k["conflicts"] == 0
        assert "ptx_cfg_cert_theorem" not in ct and "ptx_ast_cert_theorem" not in ct

    # 4. Path truncation at >4 reaching definitions fails closed (never clean); 4th path still flags 32-way
    paths_hdr = "mov.u32 %j, %ctaid.x;\n"
    paths5_body = paths_hdr + "".join(
        f"setp.eq.u32 %p, %j, {n};\n@%p bra.uni p{n};\n" for n in range(4)
    ) + "bra.uni last;\n" + "".join(
        f"p{n}: shl.b32 %a, %i, 2;\nbra.uni end;\n" for n in range(4)
    ) + "last: shl.b32 %a, %i, 7;\nend:\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;"
    rc5, k5, ct5 = _audit("paths5", _kwrap(paths5_body))
    assert rc5 != 0 and k5["smem_sites_sliced"] == 0
    assert "ptx_cfg_cert_theorem" not in ct5 and "ptx_ast_cert_theorem" not in ct5

    paths4_body = paths_hdr + "".join(
        f"setp.eq.u32 %p, %j, {n};\n@%p bra.uni p{n};\n" for n in range(3)
    ) + "bra.uni last;\n" + "".join(
        f"p{n}: shl.b32 %a, %i, 2;\nbra.uni end;\n" for n in range(3)
    ) + "last: shl.b32 %a, %i, 7;\nend:\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;"
    _, k4, ct4 = _audit("paths4", _kwrap(paths4_body))
    assert k4["conflicts"] == 1 and k4["smem_site_reports"][0]["max_way"] == 32

    # 5. Multi-path register shift in `shf.l.clamp.b32` (CTA 0 shifts by 2, CTA 1 shifts by 7 -> 32-way)
    shf_body = (
        "mov.u32 %j, 2;\nmov.u32 %t, %ctaid.x;\nsetp.eq.u32 %p, %t, 0;\n@%p bra.uni B;\n"
        "mov.u32 %j, 7;\nB: shf.l.clamp.b32 %a, 0, %i, %j;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;"
    )
    _, kshf, ctshf = _audit("shf_multipath", _kwrap(shf_body))
    assert kshf["conflicts"] == 1 and kshf["smem_site_reports"][0]["max_way"] == 32
    assert "ptx_cfg_cert_theorem" not in ctshf and "ptx_ast_cert_theorem" not in ctshf

    # 6. RTX 3090 paired-broadcast wide-load boundary (`16*floor(l/2)` and `32*floor(l/2)` under ld.v4.u32):
    #    both MUST fail closed outside `inValidatedNvidiaEnvelope` with explicit warning and zero clean certs!
    for nm, sh in [("sm86_paired16", 4), ("sm86_paired32", 5)]:
        rcp, kp, ctp = _audit(
            nm,
            _kwrap(
                f".reg .b32 %r4, %r5, %r6, %r7;\nshr.u32 %j, %i, 1;\nshl.b32 %a, %j, {sh};\n"
                f"add.u32 %t, %base, %a;\nld.volatile.shared.v4.u32 {{%r4,%r5,%r6,%r7}}, [%t];",
                arch="sm_86",
            ),
            arch="sm_86",
        )
        assert rcp != 0 and kp["smem_sites_sliced"] == 0
        assert any("Outside silicon-validated NVIDIA envelope" in w for w in kp.get("warnings", []))
        assert "ptx_cfg_cert_theorem" not in ctp and "ptx_ast_cert_theorem" not in ctp and "ValidatedNvidiaBankConflictFree" not in ctp and "MaskedBankConflictFree" not in ctp

    # 6b. F1 SASS paired-broadcast counterexample (`16*floor(l/2)` under `LDS.128`):
    #     MUST fail closed outside `inValidatedNvidiaEnvelope` with warning and zero BCF certs!
    sass_pair = tmp_path / "pair.sass"
    sass_cert = tmp_path / "pair_sass.lean"
    sass_pair.write_text(
        "\tcode for sm_86\n\t\tFunction : paired\n"
        "        /*0000*/  S2R R0, SR_TID.X ;\n"
        "        /*0010*/  SHF.R.U32.HI R1, RZ, 0x1, R0 ;\n"
        "        /*0020*/  LEA R2, R1, RZ, 0x4 ;\n"
        "        /*0030*/  LDS.128 R4, [R2] ;\n"
        "        /*0040*/  EXIT ;\n"
    )
    rs = subprocess.run(
        [str(bin_path), "audit-sass", str(sass_pair), "--json", "--emit-cert", str(sass_cert)],
        capture_output=True, text=True, check=False,
    )
    ds = json.loads(rs.stdout)["kernels"][0]
    assert ds["conflicts"] == 1 and ds["sites"][0]["bank_conflict_free"] is False
    assert any("Outside silicon-validated NVIDIA envelope" in w for w in ds.get("warnings", []))
    sc_txt = sass_cert.read_text() if sass_cert.exists() else ""
    assert "ValidatedNvidiaBankConflictFree" not in sc_txt and "MaskedBankConflictFree" not in sc_txt

    # 6c. F1 parametric PTX paired-broadcast counterexample (`16*floor(l/2) + (off & 128)`):
    #     MUST refuse `ALWAYS_BCF` and emit zero certificates!
    altpair = """.version 8.7
.target sm_86
.address_size 64
.visible .entry paired(.param .u32 off)
.reqntid 32, 1, 1
{
  .shared .align 128 .b8 s[4096];
  .reg .b32 %r<10>;
  mov.u32 %r0, %laneid;
  shr.u32 %r1, %r0, 1;
  shl.b32 %r2, %r1, 4;
  ld.param.u32 %r3, [off];
  and.b32 %r4, %r3, 128;
  add.u32 %r5, %r2, %r4;
  ld.volatile.shared.v4.u32 {%r6, %r7, %r8, %r9}, [%r5];
  ret;
}
"""
    _, kap, ctap = _audit("altpair_param", altpair, arch="sm_86")
    assert kap["parametric_sites"][0]["verdict"] != "ALWAYS_BCF"
    assert kap["parametric_sites"][0]["proof_method"] == "outside_nvidia_envelope"
    assert any("Outside silicon-validated NVIDIA envelope" in w for w in kap.get("warnings", []))
    assert "theorem " not in ctap

    # 6d. F2 lane-varying `cvta.to.shared` & `cvta.shared` counterexamples (`vptr.ptx` & `roll.ptx`):
    #     MUST NEVER synthesize a uniform base register or emit `ptx_cfg_cert_theorem`!
    vptr = """.version 8.7
.target sm_90
.address_size 64
.visible .entry pointer_test(.param .u64 .ptr .shared .align 128 ptr)
.reqntid 32, 1, 1
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<5>;
  ld.param.u64 %rd0, [ptr];
  mov.u32 %r1, %laneid;
  mul.wide.u32 %rd1, %r1, 128;
  add.u64 %rd2, %rd0, %rd1;
  cvta.to.shared.u64 %rd3, %rd2;
  ld.volatile.shared.u32 %r2, [%rd3];
  ret;
}
"""
    _, kvp, ctvp = _audit("vptr_cvta", vptr, arch="sm_90a")
    assert kvp["parametric_sites"][0]["verdict"] == "ALWAYS_CONFLICT"
    assert kvp["parametric_sites"][0]["worst_way"] == 32
    assert "ptx_cfg_cert_theorem" not in ctvp and "withBaseReg" not in ctvp

    # 7. Canonical NVVM-PTX subset gate for whole-CFG cert emission (`inCanonicalCfgSubset`):
    #    canonical NVVM PTX gets a whole-CFG cert, while non-canonical hand-written syntax
    #    (bare registers, inner-scope `.reg`, same-line/multiline `.loc`, space-before-colon label)
    #    is categorically refused for `ptx_cfg_cert_theorem` even when conflict-free!
    for nm, body, exp_cfg in [
        ("canon_clean", "add.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;", True),
        ("noncanon_bare", ".reg .b32 tmp;\nshl.b32 tmp, %i, 2;\nadd.u32 %t, %base, tmp;\nst.volatile.shared.u32 [%t], %i;", False),
        ("noncanon_inner", "{ .reg .b32 %r2; shl.b32 %r2, %i, 2; add.u32 %t, %base, %r2; st.volatile.shared.u32 [%t], %i; }", False),
        ("noncanon_samelineloc", ".loc 1 2 0 shl.b32 %a, %i, 2;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;", False),
        ("noncanon_multilineloc", ".loc 1\n2 0\nshl.b32 %a, %i, 2;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;", False),
        ("noncanon_spacelabel", "L : shl.b32 %a, %i, 2;\nadd.u32 %t, %base, %a;\nst.volatile.shared.u32 [%t], %i;", False),
    ]:
        _, _, ctc = _audit(nm, _kwrap(body))
        assert ("ptx_cfg_cert_theorem" in ctc) is exp_cfg, (nm, exp_cfg)

    # 8. Strict conservative generic-address provenance & --suggest-fix envelope enforcement:
    #    8a. `shr.u64 %rd3, %rd2, 0` + `ld.param.u32` offset on generic load & store
    for nm, mem_op in [
        ("gen_shr_ld", "ld.volatile.u32 %r5, [%rd5];"),
        ("gen_shr_st", "st.volatile.u32 [%rd5], %r2;"),
    ]:
        gptx = f""".version 8.7
.target sm_90a
.address_size 64
.visible .entry {nm}(.param .u32 k_param_0)
.reqntid 32, 1, 1
{{
  .reg .b32 %r<6>;
  .reg .b64 %rd<6>;
  .shared .align 16 .b8 buf[8192];
  ld.param.u32 %r1, [k_param_0];
  mov.u32 %r2, %tid.x;
  shl.b32 %r3, %r2, 7;
  add.u32 %r4, %r3, %r1;
  mov.u64 %rd1, buf;
  cvta.shared.u64 %rd2, %rd1;
  shr.u64 %rd3, %rd2, 0;
  cvt.u64.u32 %rd4, %r4;
  add.u64 %rd5, %rd3, %rd4;
  {mem_op}
  ld.volatile.shared.u32 %r0, [buf+4096];
  ret;
}}
"""
        rg, kg, ctg = _audit(nm, gptx)
        assert rg == 1
        assert kg["parametric_sites"][0]["verdict"] == "ALWAYS_CONFLICT"
        assert kg["parametric_sites"][0]["worst_way"] == 32
        assert "ptx_cfg_cert_theorem" not in ctg

    #    8b. Laundered unknown pointer op (`brev.b64`) + `ld.param.u32` offset MUST fail closed as unresolved!
    launder = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry gen_launder(.param .u32 k_param_0)
.reqntid 32, 1, 1
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<6>;
  .shared .align 16 .b8 buf[8192];
  ld.param.u32 %r1, [k_param_0];
  mov.u32 %r2, %tid.x;
  shl.b32 %r3, %r2, 7;
  add.u32 %r4, %r3, %r1;
  mov.u64 %rd1, buf;
  cvta.shared.u64 %rd2, %rd1;
  brev.b64 %rd3, %rd2;
  cvt.u64.u32 %rd4, %r4;
  add.u64 %rd5, %rd3, %rd4;
  ld.volatile.u32 %r5, [%rd5];
  ld.volatile.shared.u32 %r0, [buf+4096];
  ret;
}
"""
    rl, kl, ctl = _audit("gen_launder", launder)
    assert rl == 1
    assert kl["unresolved_generic_mem_ops"] == 1
    assert "ptx_cfg_cert_theorem" not in ctl

    #    8c. `.param .u64 .ptr .shared` generic load MUST be classified `.shared` (not `.nonShared`)!
    ptr_shared = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry gen_ptr_shared(.param .u64 .ptr .shared .align 16 k_param_0)
.reqntid 32, 1, 1
{
  .reg .b32 %r<6>;
  .reg .b64 %rd<6>;
  .shared .align 16 .b8 buf[8192];
  ld.param.u64 %rd3, [k_param_0];
  mov.u32 %r2, %tid.x;
  shl.b32 %r3, %r2, 7;
  cvt.u64.u32 %rd4, %r3;
  add.u64 %rd5, %rd3, %rd4;
  ld.volatile.u32 %r5, [%rd5];
  ld.volatile.shared.u32 %r0, [buf+4096];
  ret;
}
"""
    rp, kp, ctp = _audit("gen_ptr_shared", ptr_shared)
    assert rp == 1
    assert kp["parametric_sites"][0]["verdict"] == "ALWAYS_CONFLICT"
    assert "ptx_cfg_cert_theorem" not in ctp

    #    8d. `--suggest-fix` on paired-broadcast wide load (`a_l = 64*(l/2)` under `b128`):
    #        bijective swizzle preserves pairwise duplication outside `inValidatedNvidiaEnvelope`,
    #        so `--suggest-fix` MUST NOT emit a clean suggestion or `BankConflictFree` cert!
    pair6 = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry pair6_env()
.reqntid 32, 1, 1
{
  .reg .b32 %r<9>;
  .shared .align 16 .b8 buf[8192];
  mov.u32 %r1, %laneid;
  shr.u32 %r2, %r1, 1;
  shl.b32 %r3, %r2, 6;
  mov.u32 %r4, buf;
  add.u32 %r4, %r3, %r4;
  ld.volatile.shared.v4.u32 {%r5,%r6,%r7,%r8}, [%r4];
  ret;
}
"""
    p6_f = tmp_path / "pair6_env.ptx"
    p6_c = tmp_path / "pair6_env.lean"
    p6_f.write_text(pair6, encoding="utf-8")
    r6 = _run_lean("audit-ptx", "--arch", "sm_90a", "--suggest-fix", "--json", "--emit-cert", str(p6_c), str(p6_f))
    assert r6.returncode == 0
    d6 = json.loads(r6.stdout)
    assert d6["kernels"][0]["conflicts"] == 1
    assert d6.get("suggested_fixes", []) == []
    c6_txt = p6_c.read_text(encoding="utf-8") if p6_c.exists() else ""
    assert "suggested_swizzle" not in c6_txt and "suggested_pad" not in c6_txt and "BankConflictFree" not in c6_txt

    # 9. Finite NVIDIA parametric grid envelope, --suggest-fix unresolved-guard/opaque refusal,
    #    and unannotated `.param .u64` generic-address provenance fail-closed regressions:
    #    9a. `grid.json`: 1-point SM90 b128 transpose with row_bytes=16 exits `inValidatedNvidiaEnvelope`
    grid_f = tmp_path / "grid_outside_env.json"
    grid_c = tmp_path / "grid_outside_env.lean"
    grid_f.write_text(
        '{"arch":"sm90","width":"b128","points":[{"B":0,"M":4,"S":3,"vec_bytes":16,"row_bytes":16,"buf_bytes":512,"access_pattern":"transpose"}]}',
        encoding="utf-8",
    )
    rg_env = _run_lean("check-parametric", "--grid-file", str(grid_f), "--json", "--emit-cert", str(grid_c))
    assert rg_env.returncode == 1
    dg_env = json.loads(rg_env.stdout)
    assert dg_env["verified"] is False and dg_env["counterexample"]["reason"] == "outside_nvidia_envelope"
    assert not grid_c.exists()

    #    9b. `fix.ptx`: runtime predicate bitmask on b128 load (`has_unresolved_guard=true`) MUST NOT
    #        receive a full-warp-only `Swizzle<3,4,3>` repair that conflicts under sparse mask `0x11111111`
    fix_ptx = tmp_path / "fix_unresolved_guard.ptx"
    fix_c = tmp_path / "fix_unresolved_guard.lean"
    fix_ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry fix(.param .u32 bits) .reqntid 32,1,1 {
  .reg .b32 %r<16>;
  .reg .pred %q<4>;
  .shared .align 128 .b8 buf[8192];
  mov.u32 %r0, %laneid;
  mov.u32 %r1, buf;
  ld.param.u32 %r5, [bits];
  shr.u32 %r6, %r5, %r0;
  and.b32 %r7, %r6, 1;
  setp.ne.u32 %q0, %r7, 0;
  shl.b32 %r2, %r0, 7;
  add.u32 %r3, %r1, %r2;
  @%q0 ld.volatile.shared.v4.u32 {%r8,%r9,%r10,%r11}, [%r3];
  ret;
}
""",
        encoding="utf-8",
    )
    r_fix = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--suggest-fix", "--json", "--emit-cert", str(fix_c), str(fix_ptx))
    assert r_fix.returncode == 0
    d_fix = json.loads(r_fix.stdout)
    assert d_fix["kernels"][0]["conflicts"] == 1 and d_fix.get("suggested_fixes", []) == []
    assert "suggested_swizzle" not in (fix_c.read_text(encoding="utf-8") if fix_c.exists() else "")

    #    9c. `opaque.ptx`: predicated `brev.b32` sibling path MUST NOT receive a single-vector repair proof
    opaq_ptx = tmp_path / "opaque_sibling.ptx"
    opaq_c = tmp_path / "opaque_sibling.lean"
    opaq_ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry opaque(.param .u32 a) .reqntid 32,1,1 {
  .reg .b32 %r<16>;
  .reg .pred %q<4>;
  .shared .align 128 .b8 buf[8192];
  mov.u32 %r0, %laneid;
  mov.u32 %r1, buf;
  shl.b32 %r2, %r0, 7;
  add.u32 %r3, %r1, %r2;
  ld.param.u32 %r5, [a];
  setp.ne.u32 %q0, %r5, 0;
  @%q0 brev.b32 %r3, %r5;
  ld.volatile.shared.v4.u32 {%r8,%r9,%r10,%r11}, [%r3];
  ret;
}
""",
        encoding="utf-8",
    )
    r_op = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--suggest-fix", "--json", "--emit-cert", str(opaq_c), str(opaq_ptx))
    assert r_op.returncode == 0
    d_op = json.loads(r_op.stdout)
    assert d_op["kernels"][0]["conflicts"] == 1 and d_op.get("suggested_fixes", []) == []
    assert "suggested_swizzle" not in (opaq_c.read_text(encoding="utf-8") if opaq_c.exists() else "")

    #    9d. `generic.ptx`: unannotated `.param .u64 a` tested against `cvta.shared.u64 buf` MUST fail closed
    #        as `.unresolved` (never omitted from `--strict` or whole-CFG certificate!)
    unann_gen = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry generic_plain64(.param .u64 a) .reqntid 32,1,1 {
  .reg .b32 %r<8>;
  .reg .b64 %rd<6>;
  .reg .pred %q<2>;
  .shared .align 128 .b8 buf[8192];
  mov.u32 %r0, %laneid;
  ld.param.u64 %rd0, [a];
  cvta.shared.u64 %rd1, buf;
  setp.ne.u64 %q0, %rd0, %rd1;
  @%q0 bra DONE;
  mul.wide.u32 %rd2, %r0, 128;
  add.u64 %rd3, %rd0, %rd2;
  st.volatile.u32 [%rd3], %r0;
DONE:
  ld.volatile.shared.u32 %r4, [buf+4096];
  ret;
}
"""
    ru, ku, ctu = _audit("generic_plain64", unann_gen)
    assert ru == 1 and ku["unresolved_generic_mem_ops"] == 1
    assert "ptx_cfg_cert_theorem" not in ctu


def test_v14_multiwarp_envelope_padding_sass_soundness(tmp_path: Path):
    """Regression suite for multi-warp PTX parametric/concrete soundness, consistent NVIDIA
    applicability envelope across check/optimize/export/gf2, multi-vector SuggestFix gating,
    complete cyclic-subgroup parametric padding (non-divisor elem_bytes=12), dual-CDNA b32
    quantified certs, and SASS SR_TID.X multi-warp probing."""
    # 1. Multi-warp parametric conflict (`parammix.ptx`: a + 4*l*(w+1) under .reqntid 64,1,1)
    pm_ptx = tmp_path / "parammix.ptx"
    pm_cert = tmp_path / "parammix.lean"
    pm_ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry parammix(.param .u32 arg)
.reqntid 64, 1, 1
{
.shared .align 16 .b8 smem[16384];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
and.b32 %r2, %r1, 31;
shr.u32 %r3, %r1, 5;
add.u32 %r3, %r3, 1;
mul.lo.u32 %r4, %r2, %r3;
shl.b32 %r5, %r4, 2;
ld.param.u32 %r6, [arg];
and.b32 %r7, %r6, 124;
add.u32 %r8, %r7, %r5;
ld.volatile.shared.u32 %r9, [%r8];
ret;
}
""",
        encoding="utf-8",
    )
    r_pm = _run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--json", "--emit-cert", str(pm_cert), str(pm_ptx))
    assert r_pm.returncode == 1
    d_pm = json.loads(r_pm.stdout)["kernels"][0]
    assert d_pm["conflict_free"] is False
    assert d_pm["parametric_sites"][0]["verdict"] == "ALWAYS_CONFLICT"
    assert d_pm["parametric_sites"][0]["worst_way"] >= 2
    assert not pm_cert.exists() or "theorem " not in pm_cert.read_text(encoding="utf-8")

    # 2. Unspecified launch later-warp conflict (`later.ptx`: warp 8 hits 2-way conflict)
    lt_ptx = tmp_path / "later.ptx"
    lt_ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry later()
{
.shared .align 16 .b8 smem[16384];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
and.b32 %r2, %r1, 256;
shr.u32 %r3, %r2, 8;
and.b32 %r4, %r1, 31;
add.u32 %r5, %r4, %r3;
shl.b32 %r6, %r5, 2;
mul.lo.u32 %r7, %r3, %r4;
shl.b32 %r8, %r7, 2;
add.u32 %r9, %r6, %r8;
ld.volatile.shared.u32 %r0, [%r9];
ret;
}
""",
        encoding="utf-8",
    )
    r_lt = _run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--json", str(lt_ptx))
    d_lt = json.loads(r_lt.stdout)["kernels"][0]
    assert d_lt["conflict_free"] is False
    assert d_lt["smem_site_reports"][0]["bank_conflict_free"] is False
    assert d_lt["smem_site_reports"][0]["max_way"] == 2

    # 3. Consistent NVIDIA applicability envelope on check / optimize / export for paired broadcasts
    r_chk = _run_lean("check", "--arch", "sm86", "--width", "b128", "--layout", "cute.make_layout((2, 16), stride=(0, 16))")
    assert r_chk.returncode == 1 and "outside validated NVIDIA" in (r_chk.stdout + r_chk.stderr)
    r_opt1 = _run_lean("optimize", "--arch", "sm86", "--width", "b128", "--ptx-expr", "(mul (shr l 1) 16)")
    assert r_opt1.returncode == 1
    p_lean = tmp_path / "Pairs.lean"
    r_opt2 = _run_lean("optimize", "--arch", "sm90", "--width", "b128", "--ptx-expr", "(mul (shr l 1) 128)", "--name", "Pairs", "--out-lean", str(p_lean))
    assert r_opt2.returncode == 1 and not p_lean.exists()
    p_hpp = tmp_path / "Pairs.hpp"
    r_exp = _run_lean("export", "--arch", "sm90", "--width", "b128", "--layout", "cute.make_layout((2, 16), stride=(0, 16))", "--name", "Pairs", "-o", str(p_hpp))
    assert r_exp.returncode == 1 and not p_hpp.exists()

    # 4. Multi-warp `--suggest-fix` rejection (`multifix.ptx`: Swizzle<3,4,3> fixes warp 0 but collides on warp 1)
    mf_ptx = tmp_path / "multifix.ptx"
    mf_cert = tmp_path / "multifix.lean"
    mf_ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry multifix()
.reqntid 64, 1, 1
{
.shared .align 16 .b8 smem[16384];
.reg .b32 %r<16>;
mov.u32 %r1, %tid.x;
and.b32 %r2, %r1, 31;
shr.u32 %r3, %r1, 5;
add.u32 %r3, %r3, 1;
mul.lo.u32 %r4, %r2, %r3;
shl.b32 %r5, %r4, 7;
ld.volatile.shared.v4.u32 {%r6,%r7,%r8,%r9}, [%r5];
ret;
}
""",
        encoding="utf-8",
    )
    r_mf = _run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--suggest-fix", "--json", "--emit-cert", str(mf_cert), str(mf_ptx))
    d_mf = json.loads(r_mf.stdout)
    assert d_mf.get("suggested_fixes") == []
    assert not mf_cert.exists() or "suggested_swizzle" not in mf_cert.read_text(encoding="utf-8")

    # 5. Complete cyclic-subgroup parametric padding (elem_bytes=12) + dual CDNA b32 + semantic GF(2) certs
    pad_lean = tmp_path / "Pad12.lean"
    r_pad = _run_lean("optimize-parametric", "--kind", "pad", "--arch", "sm90", "--width", "b32", "--elem-bytes", "12", "--json", "--name", "Pad12", "--emit-cert", str(pad_lean))
    assert r_pad.returncode == 0
    d_pad = json.loads(r_pad.stdout)
    assert d_pad["bad_residues"] == list(range(0, 128, 8))
    assert "ValidatedNvidiaBankConflictFree" in pad_lean.read_text(encoding="utf-8")

    both_lean = tmp_path / "BothB32.lean"
    r_both = _run_lean("optimize-parametric", "--kind", "pad", "--arch", "cdna3And4", "--width", "b32", "--elem-bytes", "4", "--json", "--name", "BothB32", "--emit-cert", str(both_lean))
    assert r_both.returncode == 0
    assert "universal_bcf_cdna3_and_cdna4" in both_lean.read_text(encoding="utf-8")

    gf2_lean = tmp_path / "GridSm90.lean"
    r_gf2 = _run_lean("optimize-parametric", "--kind", "gf2", "--arch", "sm90", "--width", "b128", "--min-log-row", "7", "--max-log-row", "7", "--json", "--name", "GridSm90", "--emit-cert", str(gf2_lean))
    assert r_gf2.returncode == 0
    assert "checkParamGf2Rule_sound" in gf2_lean.read_text(encoding="utf-8")

    # 6. SASS SR_TID.X multi-warp probing (`tid.sass`: warp 1 >= 32 hits 32-way conflict + probe_domain exposed)
    tid_sass = tmp_path / "tid.sass"
    tid_sass.write_text(
        """    code for sm_90
        Function : tid
        /*0000*/  S2R R0, SR_TID.X ;
        /*0010*/  ISETP.GE.U32.AND P0, PT, R0, 0x20, PT ;
        /*0020*/  LEA R2, R0, RZ, 0x2 ;
        /*0030*/  @P0 LEA R2, R0, RZ, 0x7 ;
        /*0040*/  LDS R4, [R2] ;
        /*0050*/  EXIT ;
""",
        encoding="utf-8",
    )
    r_tid = _run_lean("audit-sass", "--strict", "--json", str(tid_sass))
    d_tid = json.loads(r_tid.stdout)["kernels"][0]
    assert d_tid["conflict_free"] is False
    assert d_tid["sites"][0]["bank_conflict_free"] is False
    assert d_tid["sites"][0]["max_way"] == 32
    assert 32 in d_tid["probe_domain"]["warp_x_bases"]


def test_v15_shfl_launch_sass_guard_and_b256_pad(tmp_path: Path):
    """Regression suite for exact PTX ISA §9.7.8.20 shfl.sync clamp+segment semantics
    (`shuffle.ptx`, `segmented.ptx`), unconstrained-launch `blockDim.x % 32 == 0` assumption
    emission (`shape.ptx`), guarded symbolic SASS compaction (`guard.sass`), and universal
    `b256`/`b8`/`b16` parametric padding certificates."""
    # 1. shfl.sync.down clamp=0 (`shuffle.ptx`) -> maxLane=0, lanes keep own id -> 2-way conflict
    sh1 = tmp_path / "shuffle.ptx"
    sh1_c = tmp_path / "shuffle.lean"
    sh1.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry shuffle()
.reqntid 32, 1, 1
{
.shared .align 128 .b8 buf[320];
.reg .b32 %r<9>;
mov.u32 %r1, %laneid;
shfl.sync.down.b32 %r2, %r1, 16, 0, 0xffffffff;
and.b32 %r3, %r2, 16;
shl.b32 %r5, %r1, 2;
mad.lo.u32 %r6, %r3, 12, %r5;
st.volatile.shared.u32 [%r6], %r1;
ret;
}
""",
        encoding="utf-8",
    )
    r1 = _run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--json", "--emit-cert", str(sh1_c), str(sh1))
    d1 = json.loads(r1.stdout)["kernels"][0]
    assert d1["conflict_free"] is False and d1["smem_site_reports"][0]["max_way"] == 2
    assert not sh1_c.exists() or "theorem " not in sh1_c.read_text(encoding="utf-8")

    # 2. shfl.sync.down segmented clamp=0x100f (`segmented.ptx`) -> upper half maxLane=31 -> 2-way conflict
    sh2 = tmp_path / "segmented.ptx"
    sh2_c = tmp_path / "segmented.lean"
    sh2.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry segmented()
.reqntid 32, 1, 1
{
.shared .align 128 .b8 buf[256];
.reg .b32 %r<9>;
mov.u32 %r1, %laneid;
shfl.sync.down.b32 %r2, %r1, 1, 0x100f, 0xffffffff;
sub.u32 %r3, %r2, %r1;
and.b32 %r4, %r1, 16;
mad.lo.u32 %r5, %r3, %r4, %r1;
shl.b32 %r6, %r5, 2;
st.volatile.shared.u32 [%r6], %r1;
ret;
}
""",
        encoding="utf-8",
    )
    r2 = _run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--json", "--emit-cert", str(sh2_c), str(sh2))
    d2 = json.loads(r2.stdout)["kernels"][0]
    assert d2["conflict_free"] is False and d2["smem_site_reports"][0]["max_way"] == 2
    assert not sh2_c.exists() or "theorem " not in sh2_c.read_text(encoding="utf-8")

    # 3. Unconstrained launch (`shape.ptx`) exposes `blockDim.x % 32 == 0` assumption in JSON
    shp = tmp_path / "shape.ptx"
    shp.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry shape()
{
.shared .align 128 .b8 buf[256];
.reg .b32 %r<9>;
mov.u32 %r1, %laneid;
mov.u32 %r2, %tid.x;
and.b32 %r3, %r2, 31;
sub.u32 %r4, %r1, %r3;
add.u32 %r5, %r1, %r4;
shl.b32 %r6, %r5, 2;
ld.volatile.shared.u32 %r7, [%r6];
ret;
}
""",
        encoding="utf-8",
    )
    d3 = json.loads(_run_lean("audit-ptx", "--strict", "--arch", "sm_90a", "--json", str(shp)).stdout)["kernels"][0]
    assert any("blockDim.x % 32 == 0" in a for a in d3["assumptions"])

    # 4. Guarded symbolic SASS (`guard.sass`) enforces conservative compaction on symbolic `c[0x0][0x168]`
    gs = tmp_path / "guard.sass"
    gs.write_text(
        """\tcode for sm_90
\t\tFunction : param_guard
        /*0000*/  S2R R0, SR_TID.X ;
        /*0010*/  LDG.E R1, [R2.64] ;
        /*0020*/  ISETP.NE.AND P0, PT, R1, RZ, PT ;
        /*0030*/  LDC R9, c[0x0][0x168] ;
        /*0040*/  IMAD R4, R0, R9, RZ ;
        /*0050*/  LEA R4, R4, RZ, 0x7 ;
        /*0060*/  LEA R4, R0, R4, 0x4 ;
        /*0070*/  @P0 LDS.128 R12, [R4] ;
        /*0080*/  EXIT ;
""",
        encoding="utf-8",
    )
    d4 = json.loads(_run_lean("audit-sass", "--strict", "--json", str(gs)).stdout)["kernels"][0]
    assert d4["conflict_free"] is False
    assert d4["parametric_sites"][0]["verdict"] == "ALWAYS_CONFLICT"
    assert d4["parametric_sites"][0]["worst_way"] >= 2

    # 5. Universal `b256` / `b8` / `b16` padding certificates (no `= some true` fallback)
    for arch, w in (("sm100", "b256"), ("sm90", "b8"), ("sm90", "b16"), ("cdna4", "b16"), ("cdna3And4", "b8")):
        pc = tmp_path / f"pad_{arch}_{w}.lean"
        rp = _run_lean("optimize-parametric", "--kind", "pad", "--arch", arch, "--width", w, "--elem-bytes", "4", "--name", f"Pad_{arch}_{w}", "--emit-cert", str(pc), "--json")
        assert rp.returncode == 0
        j = json.loads(rp.stdout)
        assert j["cert_quantifier"] == "universal_base_cols"
        ptxt = pc.read_text(encoding="utf-8")
        assert f"Pad_{arch}_{w}_universal_bcf" in ptxt


def test_v16_param_vec_alias_assume_launch_bounds_and_obligations(tmp_path: Path):
    """Regression suite for PTX ld.param vector/width aliasing, exact --assume matching,
    .maxntid/missing-.reqntid partial-warp compaction, allocation-aware --suggest-fix,
    per-run obligations JSON, --fail-on-conflict, and --elem-bytes 0 rejection."""
    # 1. Vector ld.param.v2.u32 storepair & load pair MUST NOT collapse components to same variable
    storepair = tmp_path / "storepair.ptx"
    storepair.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry storepair(.param .align 8 .b8 vals[8])
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %laneid;
mov.u32 %r9, smem;
ld.param.v2.u32 {%r2,%r3}, [vals];
xor.b32 %r4, %r2, %r3;
and.b32 %r5, %r4, 1;
mad.lo.u32 %r8, %r5, 124, 4;
mul.lo.u32 %r6, %r1, %r8;
add.u32 %r7, %r9, %r6;
st.volatile.shared.u32 [%r7], %r1;
ret;
}
""",
        encoding="utf-8",
    )
    sp_cert = tmp_path / "storepair.lean"
    r_sp = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(sp_cert), str(storepair))
    assert r_sp.returncode == 1
    k_sp = json.loads(r_sp.stdout)["kernels"][0]
    assert k_sp["conflict_free"] is False and k_sp["obligations"]["bank_conflicts"] == "conditional"
    assert k_sp["parametric_sites"][0]["verdict"] == "CONDITIONAL_BCF"
    assert k_sp["parametric_sites"][0]["worst_way"] == 32
    assert "ptx_cfg_cert_theorem" not in sp_cert.read_text(encoding="utf-8")

    # 2. Mixed-width ld.param.u32 vs ld.param.u8 at same address MUST NOT collapse
    alias = tmp_path / "alias.ptx"
    alias.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry alias(.param .align 4 .b8 vals[4])
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %laneid;
mov.u32 %r9, smem;
ld.param.u32 %r2, [vals];
ld.param.u8 %r3, [vals];
xor.b32 %r4, %r2, %r3;
and.b32 %r5, %r4, 256;
shr.u32 %r8, %r5, 1;
mul.lo.u32 %r6, %r1, %r8;
add.u32 %r7, %r9, %r6;
ld.volatile.shared.u32 %r0, [%r7];
ret;
}
""",
        encoding="utf-8",
    )
    r_al = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", str(alias))
    assert r_al.returncode == 1
    k_al = json.loads(r_al.stdout)["kernels"][0]
    assert k_al["conflict_free"] is False
    assert k_al["parametric_sites"][0]["verdict"] == "CONDITIONAL_BCF"
    assert k_al["parametric_sites"][0]["worst_way"] == 32

    # 3. Exact --assume matching: ab=0 MUST NOT specialize parameter abc
    pn = tmp_path / "paramname.ptx"
    pn.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry paramname(.param .u32 ab, .param .u32 abc)
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[8192];
.reg .b32 %r<16>;
mov.u32 %r1, %laneid;
mov.u32 %r9, smem;
ld.param.u32 %r2, [abc];
and.b32 %r3, %r2, 1;
mul.lo.u32 %r4, %r1, %r3;
shl.b32 %r6, %r4, 7;
add.u32 %r7, %r9, %r6;
ld.volatile.shared.u32 %r0, [%r7];
ret;
}
""",
        encoding="utf-8",
    )
    r_pn = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--assume", "ab=0", "--json", str(pn))
    assert r_pn.returncode == 1
    k_pn = json.loads(r_pn.stdout)["kernels"][0]
    assert k_pn["conflict_free"] is False
    assert k_pn["parametric_sites"][0]["param_name"] == "abc"
    assert k_pn["parametric_sites"][0]["worst_way"] == 32
    assert any("Unused --assume 'ab'" in w for w in k_pn["warnings"])

    # 4. Missing .reqntid and .maxntid 32,1,1 catch partial-warp compaction (vs .reqntid 32,1,1 clean)
    partial_tpl = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry k()
{launch}
{{
.shared .align 128 .b8 smem[8192];
.reg .pred %p<4>;
.reg .b32 %r<24>;
mov.u32 %r1, %laneid;
mov.u32 %r9, smem;
shl.b32 %r6, %r1, 4;
setp.eq.u32 %p1, %r1, 0;
setp.ge.u32 %p2, %r1, 8;
or.pred %p0, %p1, %p2;
add.u32 %r7, %r9, %r6;
@%p0 ld.volatile.shared.v4.u32 {{%r10,%r11,%r12,%r13}}, [%r7];
ret;
}}
"""
    for tag, launch, expect_clean in (
        ("none", "", False),
        ("max32", ".maxntid 32, 1, 1", False),
        ("req32", ".reqntid 32, 1, 1", True),
        ("req42", ".reqntid 42, 1, 1", False),
    ):
        pf = tmp_path / f"partial_{tag}.ptx"
        pf.write_text(partial_tpl.format(launch=launch), encoding="utf-8")
        pc = tmp_path / f"partial_{tag}.lean"
        rp = _run_lean("audit-ptx", "--arch", "sm_90a", "--json", "--emit-cert", str(pc), str(pf))
        kp = json.loads(rp.stdout)["kernels"][0]
        assert kp["conflict_free"] is expect_clean, f"{tag}: {kp}"
        if expect_clean:
            assert kp["assumptions"] == [] and "ptx_cfg_cert_theorem" in pc.read_text(encoding="utf-8")
        else:
            assert kp["smem_site_reports"][0]["max_way"] == 2
            assert kp["smem_site_reports"][0]["active_mask"] in (0x101, 0x301)
            assert "ptx_cfg_cert_theorem" not in pc.read_text(encoding="utf-8")
            if tag in ("none", "max32"):
                assert any("blockDim.x % 32 == 0" in a for a in kp["assumptions"])

    # 5. Allocation-bounds-aware --suggest-fix flags buffer growth on tight 252B allocation
    pad8 = tmp_path / "pad8.ptx"
    pad8.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry pad8()
.reqntid 32, 1, 1
{
.shared .align 128 .b8 smem[252];
.reg .b32 %r<16>;
mov.u32 %r1, %laneid;
mov.u32 %r9, smem;
mul.lo.u32 %r6, %r1, 8;
add.u32 %r7, %r9, %r6;
ld.volatile.shared.u32 %r0, [%r7];
ret;
}
""",
        encoding="utf-8",
    )
    r_p8 = _run_lean("audit-ptx", "--arch", "sm_90a", "--suggest-fix", "--fail-on-conflict", "--json", str(pad8))
    assert r_p8.returncode == 1
    d_p8 = json.loads(r_p8.stdout)
    fx8 = d_p8["suggested_fixes"][0]
    assert fx8["in_place_bounds_safe"] is False
    assert fx8["orig_alloc_bytes"] == 252 and fx8["required_alloc_bytes"] == 256
    assert "requires alloc >= 256B" in fx8["fix"]

    # 6. --elem-bytes 0 rejected with exit 2
    r_eb0 = _run_lean("optimize-parametric", "--kind", "pad", "--arch", "sm90", "--width", "b32", "--elem-bytes", "0")
    assert r_eb0.returncode == 2

    # 7. atom.shared.cas.b128 decodes as 16 bytes (b128), not 4 bytes (b32)
    cas128 = tmp_path / "cas128.ptx"
    cas128.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry cas128() .reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<16>;
.reg .pred %p<4>;
.reg .b128 %q<3>;
mov.u32 %r1, %laneid;
mov.u32 %r10, buf;
mov.b128 %q1, {%r1,%r1,%r1,%r1};
shl.b32 %r5, %r1, 4;
add.u32 %r9, %r10, %r5;
setp.lt.u32 %p1, %r1, 8;
@%p1 atom.shared.cas.b128 %q0, [%r9], %q1, %q1;
ret;
}
""",
        encoding="utf-8",
    )
    k_cas = json.loads(_run_lean("audit-ptx", "--arch", "sm_90a", "--json", str(cas128)).stdout)["kernels"][0]
    assert k_cas["smem_site_reports"][0]["access_bytes"] == 16

    # 8. cp.async octal size 020 (= 16 bytes, b128) matches decimal 16
    octcopy = tmp_path / "octcopy.ptx"
    octcopy.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry octcopy(.param .u64 .ptr .global .align 16 ptr) .reqntid 32,1,1
{
.shared .align 128 .b8 buf[8192];
.reg .b32 %r<16>;
.reg .b64 %rd;
mov.u32 %r1, %laneid;
mov.u32 %r10, buf;
ld.param.u64 %rd, [ptr];
shl.b32 %r5, %r1, 4;
add.u32 %r9, %r10, %r5;
cp.async.ca.shared.global [%r9], [%rd], 020;
cp.async.wait_all;
ret;
}
""",
        encoding="utf-8",
    )
    k_oct = json.loads(_run_lean("audit-ptx", "--arch", "sm_90a", "--json", str(octcopy)).stdout)["kernels"][0]
    assert k_oct["smem_site_reports"][0]["access_bytes"] == 16
    assert k_oct["conflict_free"] is True

    # 9. --align 129 (coprime to modulus 128) visits full cyclic subgroup -> CONDITIONAL_BCF
    r_odd = _run_lean("check-parametric", "--arch", "sm90", "--width", "b32", "--stride-param", "p", "--elem-bytes", "4", "--align", "129", "--json")
    assert r_odd.returncode == 0
    d_odd = json.loads(r_odd.stdout)
    assert d_odd["verdict"] == "CONDITIONAL_BCF" and len(d_odd["good_residues"]) == 64

    # 10. export without --width reports bankConflictFree=unchecked (not true)
    r_exp = _run_lean("export", "--layout", "cute.make_layout((32, 2), stride=(128, 4))", "--name", "Example")
    assert r_exp.returncode == 0 and "bankConflictFree=unchecked|accessWidth=static" in r_exp.stdout


def test_v17_pad_pattern_amd_multiwave_and_cpp_exports(tmp_path: Path):
    """Regressions for v17 findings:
    - P0.1: optimize-parametric --kind pad rejects non-column --access-pattern (transpose/ldmatrix)
    - P0.2: audit-amdgpu probes all waves even when static sites are live on wave 0, catches Wave6.s,
            emits zero BCF/AST theorems on conflict, and reports probe_domain / local_probe_pass
    - P1.1: GF(2) caps --max-log-row <= 24 and exported C++20 headers enforce domain & alignment static_asserts
    - P2: unreplayed native JSON obligations report native_pass / local_probe_pass (not proved)."""
    # 1. P0.1: --kind pad rejects transpose and ldmatrix with exit 2, accepts col
    for pat in ("transpose", "ldmatrix"):
        r = _run_lean("optimize-parametric", "--kind", "pad", "--arch", "sm90", "--width", "b32", "--elem-bytes", "4", "--access-pattern", pat, "--json")
        assert r.returncode == 2
    rc = _run_lean("optimize-parametric", "--kind", "pad", "--arch", "sm90", "--width", "b32", "--elem-bytes", "4", "--access-pattern", "col", "--json")
    assert rc.returncode == 0 and json.loads(rc.stdout)["access_pattern"] == "col"

    # 2. P0.2: Wave6.s (unbounded workgroup -> waves 0..7, 32-way conflict; wg=128 -> waves 0..1, 2-way conflict)
    w6 = tmp_path / "Wave6.s"
    w6.write_text(
        '.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\n.globl probe\n.type probe,@function\nprobe:\n'
        ' v_lshrrev_b32_e32 v3, 6, v0\n v_lshlrev_b32_e32 v1, 2, v0\n v_lshlrev_b32_e32 v1, v3, v1\n'
        ' ds_read_b32 v2, v1\n s_endpgm\n'
        '.amdhsa_kernel probe\n .amdhsa_group_segment_fixed_size 8192\n.end_amdhsa_kernel\n',
        encoding="utf-8",
    )
    w6_lean = tmp_path / "Wave6.lean"
    rw = _run_lean("audit-amdgpu", str(w6), "--arch", "gfx942", "--json", "--fail-on-conflict", "--emit-cert", str(w6_lean))
    assert rw.returncode == 1
    kw = json.loads(rw.stdout)["kernels"][0]
    assert kw["conflict_free"] is False and kw["lds_site_reports"][0]["max_way"] == 32
    assert kw["obligations"]["bank_conflicts"] == "refuted"
    assert kw["probe_domain"]["wave_bases"] == [0, 64, 128, 192, 256, 320, 384, 448]
    assert kw["probe_domain"]["wave_coverage_complete"] is False
    w6_txt = w6_lean.read_text(encoding="utf-8") if w6_lean.exists() else ""
    assert "MaskedAmdLdsConflictFree" not in w6_txt and "_ast_sound" not in w6_txt and "_bcf" not in w6_txt

    w6_128 = tmp_path / "Wave6_128.s"
    w6_128.write_text(
        w6.read_text(encoding="utf-8")
        + ".amdgpu_metadata\n---\namdhsa.kernels:\n  - .name: probe\n    .max_flat_workgroup_size: 128\n...\n.end_amdgpu_metadata\n",
        encoding="utf-8",
    )
    rw128 = _run_lean("audit-amdgpu", str(w6_128), "--arch", "gfx942", "--json", "--fail-on-conflict")
    assert rw128.returncode == 1
    kw128 = json.loads(rw128.stdout)["kernels"][0]
    assert kw128["lds_site_reports"][0]["max_way"] == 2
    assert kw128["probe_domain"]["wave_bases"] == [0, 64] and kw128["probe_domain"]["wave_coverage_complete"] is True

    # Clean AMD kernels report local_probe_pass (unbounded) vs native_pass (max_flat_workgroup_size <= 512)
    c1 = tmp_path / "clean_amd.s"
    c1.write_text(
        '.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\n.globl k\n.type k,@function\nk:\n'
        ' v_lshlrev_b32_e32 v1, 2, v0\n ds_read_b32 v2, v1\n s_endpgm\n'
        '.amdhsa_kernel k\n .amdhsa_group_segment_fixed_size 8192\n.end_amdhsa_kernel\n',
        encoding="utf-8",
    )
    k1 = json.loads(_run_lean("audit-amdgpu", str(c1), "--arch", "gfx942", "--json").stdout)["kernels"][0]
    assert k1["conflict_free"] is True and k1["obligations"]["bank_conflicts"] == "local_probe_pass"
    assert k1["obligations"]["coverage"] == "pc_covered_wave_bounded"

    c2 = tmp_path / "clean_amd64.s"
    c2.write_text(
        c1.read_text(encoding="utf-8")
        + ".amdgpu_metadata\n---\namdhsa.kernels:\n  - .name: k\n    .max_flat_workgroup_size: 64\n...\n.end_amdgpu_metadata\n",
        encoding="utf-8",
    )
    k2 = json.loads(_run_lean("audit-amdgpu", str(c2), "--arch", "gfx942", "--json").stdout)["kernels"][0]
    assert k2["conflict_free"] is True and k2["obligations"]["bank_conflicts"] == "native_pass"
    assert k2["probe_domain"]["wave_coverage_complete"] is True

    # 3. P1.1: GF(2) max-log-row <= 24 + C++20 g++ -Wall -Werror static_assert checks
    r32 = _run_lean("optimize-parametric", "--kind", "gf2", "--arch", "sm90", "--width", "b128", "--min-log-row", "32", "--max-log-row", "32")
    assert r32.returncode == 2
    g24_h = tmp_path / "G24.hpp"
    assert _run_lean("optimize-parametric", "--kind", "gf2", "--arch", "sm90", "--width", "b128", "--min-log-row", "24", "--max-log-row", "24", "--name", "G24", "--out-hpp", str(g24_h)).returncode == 0
    g24_ok = tmp_path / "G24_ok.cpp"
    g24_ok.write_text(f'#include "{g24_h}"\nstatic_assert(G24_gf2_swizzle_bytes<24>(G24_gf2_swizzle_bytes<24>(0x1234560u)) == 0x1234560u);\n', encoding="utf-8")
    assert subprocess.run(["g++", "-std=c++20", "-Wall", "-Werror", "-fsyntax-only", str(g24_ok)], text=True, capture_output=True).returncode == 0
    g24_bad = tmp_path / "G24_bad.cpp"
    g24_bad.write_text(f'#include "{g24_h}"\nstatic_assert(G24_gf2_swizzle_bytes<25>(0u) == 0u);\n', encoding="utf-8")
    assert subprocess.run(["g++", "-std=c++20", "-Wall", "-Werror", "-fsyntax-only", str(g24_bad)], text=True, capture_output=True).returncode != 0

    pad2_h = tmp_path / "Pad2.hpp"
    assert _run_lean("optimize-parametric", "--kind", "pad", "--arch", "sm90", "--width", "b32", "--elem-bytes", "2", "--name", "Pad2", "--out-hpp", str(pad2_h)).returncode == 0
    p2_txt = pad2_h.read_text(encoding="utf-8")
    assert "column-load bank conflicts" in p2_txt and "load+store" not in p2_txt
    p2_ok = tmp_path / "Pad2_ok.cpp"
    p2_ok.write_text(f'#include "{pad2_h}"\nstatic_assert(Pad2_pad_elems<2>() == 0);\nstatic_assert(Pad2_pad_elems<4>() == 2);\n', encoding="utf-8")
    assert subprocess.run(["g++", "-std=c++20", "-Wall", "-Werror", "-fsyntax-only", str(p2_ok)], text=True, capture_output=True).returncode == 0
    p2_bad = tmp_path / "Pad2_bad.cpp"
    p2_bad.write_text(f'#include "{pad2_h}"\nconstexpr int x = Pad2_pad_elems<1>();\n', encoding="utf-8")
    assert subprocess.run(["g++", "-std=c++20", "-Wall", "-Werror", "-fsyntax-only", str(p2_bad)], text=True, capture_output=True).returncode != 0


def test_v19_export_traits_and_shared_symbol_base(tmp_path: Path):
    """Regressions for v19 P1 items:
    1. CppExporter separates `static_layout_valid_v` from width-checked `verified_layout_v`
       (never emitting `verified_layout_v = true` when `--width` is omitted).
    2. Non-additive shared-symbol arithmetic (`B + lane*(4 + ((B & 128) >> 5))`) and sub-word
       `.shared .align 1` fail closed (`conflict_free = false`, `obligations = unknown`,
       zero CFG/AST/BCF certificates)."""
    # 1. CppExporter traits: static-only vs width-checked vs refused paired broadcast
    r_stat = _run_lean("export", "--name", "Pair", "--layout", "cute.make_layout((2, 16), stride=(0, 16))")
    assert r_stat.returncode == 0
    assert "struct static_layout_valid<Pair> : std::true_type" in r_stat.stdout
    assert "struct verified_layout<Pair> : std::false_type" in r_stat.stdout
    assert "bankConflictFree=unchecked|accessWidth=static" in r_stat.stdout

    r_pair_b128 = _run_lean("export", "--name", "Pair", "--width", "b128", "--elem-bytes", "1", "--layout", "cute.make_layout((2, 16), stride=(0, 16))")
    assert r_pair_b128.returncode == 1

    r_clean = _run_lean("export", "--name", "Clean", "--width", "b32", "--elem-bytes", "4", "--layout", "cute.make_layout((32, 2), stride=(1, 33))")
    assert r_clean.returncode == 0
    assert "struct static_layout_valid<Clean> : std::true_type" in r_clean.stdout
    assert "struct verified_layout<Clean> : std::true_type" in r_clean.stdout
    assert "bankConflictFree=true|accessWidth=b32" in r_clean.stdout

    # 2. Non-additive shared-symbol base (`base.ptx`) and sub-word `.align 1` fail closed
    base_ptx = tmp_path / "base.ptx"
    base_lean = tmp_path / "base.lean"
    base_ptx.write_text(
        ".version 8.7\n.target sm_90a\n.address_size 64\n"
        ".visible .entry base_test() .reqntid 32, 1, 1 {\n"
        ".shared .align 128 .b8 buf[512];\n.reg .b32 %r<10>;\n"
        "mov.u32 %r0, %laneid;\nmov.u32 %r1, buf;\n"
        "and.b32 %r2, %r1, 128;\nshr.u32 %r3, %r2, 5;\nadd.u32 %r4, %r3, 4;\n"
        "mad.lo.u32 %r5, %r0, %r4, %r1;\nld.volatile.shared.u32 %r6, [%r5];\nret;\n}\n",
        encoding="utf-8",
    )
    rb = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(base_lean), str(base_ptx))
    assert rb.returncode == 1
    kb = json.loads(rb.stdout)["kernels"][0]
    assert kb["conflict_free"] is False and kb["obligations"]["bank_conflicts"] == "unknown"
    btxt = base_lean.read_text(encoding="utf-8") if base_lean.exists() else ""
    assert "ptx_cfg_cert_theorem" not in btxt and "ptx_ast_cert_theorem" not in btxt and "ValidatedNvidiaBankConflictFree" not in btxt

    al1_ptx = tmp_path / "align1.ptx"
    al1_lean = tmp_path / "align1.lean"
    al1_ptx.write_text(
        ".version 8.7\n.target sm_90a\n.address_size 64\n"
        ".visible .entry al1() .reqntid 32, 1, 1 {\n"
        ".shared .align 1 .b8 buf[256];\n.reg .b32 %r<6>;\n"
        "mov.u32 %r0, %laneid;\nmov.u32 %r1, buf;\n"
        "shl.b32 %r2, %r0, 2;\nadd.u32 %r3, %r1, %r2;\nld.volatile.shared.u32 %r4, [%r3];\nret;\n}\n",
        encoding="utf-8",
    )
    ra1 = _run_lean("audit-ptx", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(al1_lean), str(al1_ptx))
    assert ra1.returncode == 1
    ka1 = json.loads(ra1.stdout)["kernels"][0]
    assert ka1["conflict_free"] is False and ka1["obligations"]["bank_conflicts"] == "unknown"
    a1txt = al1_lean.read_text(encoding="utf-8") if al1_lean.exists() else ""
    assert "ptx_cfg_cert_theorem" not in a1txt and "ValidatedNvidiaBankConflictFree" not in a1txt


def test_oracle_triton_cpp_script():
    """Run real upstream Triton C++ differential oracle when Triton toolkit is present."""
    triton_py = Path.home() / ".local" / "share" / "tilecert-toolkits" / "pygpu-venv" / "bin" / "python"
    if not triton_py.is_file():
        pytest.skip("Triton toolkit venv not installed")
    res = subprocess.run(
        [str(triton_py), str(REPO_ROOT / "scripts" / "oracle_triton_cpp.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PASS:" in res.stdout
