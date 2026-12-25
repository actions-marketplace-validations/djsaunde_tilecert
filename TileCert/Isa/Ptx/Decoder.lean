/-
  TileCert/Isa/Ptx/Decoder.lean
  =============================
  Single shared strict-allowlist NVPTX instruction decoder and explicit shared-memory
  site recognizer used by BOTH the symbolic address slicer (`Slicer.lean`), the
  loop-WAR analyzer (`LoopWar.lean`), the native auditor (`Audit.lean`), and the
  whole-CFG certificate lowerer (`CfgEmit.lean`).

  Design discipline (fail-closed allowlist):
  - Every supported arithmetic, conversion, predicate, and bit-manipulation instruction
    is matched by exact enumerated `(opcode, width, arity)` tuple rather than prefix
    matching.
  - Any unmodeled PTX modifier (`.sat`, `.cc`, `.c`, `.rn`/`.rz`/`.rm`/`.rp`, `.ftz`,
    `.approx`, `.relu`, 16-bit `mul.hi`, 64-bit `shr`/`div`/`rem`/`min`/`max`/`mul.hi`,
    3-operand compound `setp.<cmp>.{and,or,xor}.*`, signed `bfe.s32`, 64-bit `bfi.b64`,
    non-default `prmt`, non-full-warp `elect.sync`/`shfl.sync` member masks, etc.)
    returns `none` so callers MUST invalidate all destination registers/predicates and
    refuse affected certificates.
  - Explicit shared-memory site classification (`classifyExplicitSmemOp?`) is shared
    1-for-1 between the native auditor and `CfgEmit.lean`, backed by an exact
    site-inventory parity gate.
-/
import TileCert.Isa.Ptx.SymExpr

namespace TileCert.Isa

open TileCert.Hardware

/-- Decoded strict-allowlist binary integer PTX instruction. -/
structure PtxDecodedBinOp where
  op                 : PtxBinOp
  is16BitDst         : Bool := false
  is16BitSignedIn    : Bool := false
  is16BitUnsignedIn  : Bool := false
  /-- `true` iff `evalPtxBinOp op` in 32-bit `UInt32` arithmetic is exact for the
      low 32 bits of the PTX instruction's destination without extra masking. -/
  cfgExact32         : Bool := false
  deriving Repr, BEq, DecidableEq

/-- Decoded strict-allowlist `mad` integer PTX instruction. -/
structure PtxDecodedMad where
  mulOp       : PtxBinOp
  is16BitDst  : Bool := false
  cfgExact32  : Bool := false
  deriving Repr, BEq, DecidableEq

/-- Decoded strict-allowlist unary integer PTX instruction. -/
structure PtxDecodedUnOp where
  op           : PtxUnOp
  is16BitDst   : Bool := false
  is16BitSextIn : Bool := false
  deriving Repr, BEq, DecidableEq

/-- Decoded strict-allowlist integer `cvt.<dtype>.<stype>` instruction. -/
structure PtxDecodedCvt where
  extOp?           : Option PtxUnOp
  dstWidth         : Nat
  dstSigned        : Bool := false
  /-- `true` iff both source and destination are 32-bit or 64-bit integers (so low 32
      bits are preserved identically by a plain `.mov` in 32-bit CFG certificates). -/
  cfgExact32Ident  : Bool
  deriving Repr, BEq, DecidableEq

/-- Decoded strict-allowlist 2-operand `setp.<cmp>.<type>` instruction. -/
structure PtxDecodedSetp where
  cmpOp   : PtxCmpOp
  signed  : Bool
  width   : Nat   -- 16 or 32
  deriving Repr, BEq, DecidableEq

/-- True iff `d` is a single PTX register token (not a vector tuple `{...}` or pipe pair `a|b`). -/
@[inline] def isSinglePtxRegName (d : String) : Bool :=
  let t := trimS d
  t.startsWith "%" && !t.contains '|' && !t.contains '{' && !t.contains '}' &&
  !t.contains ',' && !t.contains ' '

/-- True iff `tok` is a literal full-warp 32-bit member mask (`0xffffffff`, `-1`, `4294967295`). -/
@[inline] def isFullWarpMemberMaskTok (tok : String) : Bool :=
  match parseIntConst? (trimS tok) with
  | some iv => ((iv % (0x100000000 : Int)).toNat) == 0xFFFFFFFF
  | none => false

/-- Strict-allowlist decoder for integer binary PTX instructions (`srcs.size == 2`).
    Rejects `.sat`, `.cc`, `.c`, `.rn`/`.rz`, float ops, 16-bit `mul.hi`, and unsafe 64-bit ops. -/
def decodePtxBinOp? (op : String) (srcs : Array String) : Option PtxDecodedBinOp :=
  if srcs.size != 2 then none
  else match op with
  -- Exact 32-bit integer arithmetic (no `.sat`, `.cc`, `.c`)
  | "add.u32" | "add.s32" => some { op := .add, cfgExact32 := true }
  | "sub.u32" | "sub.s32" => some { op := .sub, cfgExact32 := true }
  | "mul.lo.u32" | "mul.lo.s32" | "mul.wide.u32" | "mul.wide.s32" =>
      some { op := .mul, cfgExact32 := true }
  | "mul.hi.u32" => some { op := .mulHiU, cfgExact32 := true }
  | "mul.hi.s32" => some { op := .mulHiS, cfgExact32 := true }
  | "div.u32" => some { op := .div, cfgExact32 := true }
  | "div.s32" => some { op := .sdiv, cfgExact32 := true }
  | "rem.u32" => some { op := .rem, cfgExact32 := true }
  | "rem.s32" => some { op := .srem, cfgExact32 := true }
  | "shl.b32" => some { op := .shl, cfgExact32 := true }
  | "shr.b32" | "shr.u32" => some { op := .shr, cfgExact32 := true }
  | "shr.s32" => some { op := .ashr, cfgExact32 := true }
  | "and.b32" => some { op := .band, cfgExact32 := true }
  | "or.b32"  => some { op := .bor, cfgExact32 := true }
  | "xor.b32" => some { op := .bxor, cfgExact32 := true }
  | "min.u32" => some { op := .minU, cfgExact32 := true }
  | "min.s32" => some { op := .minS, cfgExact32 := true }
  | "max.u32" => some { op := .maxU, cfgExact32 := true }
  | "max.s32" => some { op := .maxS, cfgExact32 := true }
  -- Exact 16-bit ops whose `evalPtxBinOp` semantics are self-contained in 32-bit registers
  | "mul.wide.u16" => some { op := .mulWideU16, cfgExact32 := true }
  | "mul.wide.s16" => some { op := .mulWideS16, cfgExact32 := true }
  | "shr.b16" | "shr.u16" => some { op := .shr16, cfgExact32 := true }
  | "shr.s16" => some { op := .ashr16, cfgExact32 := true }
  | "shl.b16" => some { op := .shl16, cfgExact32 := true }
  -- Exact 16-bit wrapping ops (Slicer applies exact 16-bit ext/trunc; CFG emitter invalidates)
  | "add.u16" | "add.s16" => some { op := .add, is16BitDst := true }
  | "sub.u16" | "sub.s16" => some { op := .sub, is16BitDst := true }
  | "mul.lo.u16" | "mul.lo.s16" => some { op := .mul, is16BitDst := true }
  | "and.b16" => some { op := .band, is16BitDst := true }
  | "or.b16"  => some { op := .bor, is16BitDst := true }
  | "xor.b16" => some { op := .bxor, is16BitDst := true }
  | "div.s16" => some { op := .sdiv, is16BitDst := true, is16BitSignedIn := true }
  | "rem.s16" => some { op := .srem, is16BitDst := true, is16BitSignedIn := true }
  | "min.s16" => some { op := .minS, is16BitDst := true, is16BitSignedIn := true }
  | "max.s16" => some { op := .maxS, is16BitDst := true, is16BitSignedIn := true }
  | "div.u16" => some { op := .div, is16BitDst := true, is16BitUnsignedIn := true }
  | "rem.u16" => some { op := .rem, is16BitDst := true, is16BitUnsignedIn := true }
  | "min.u16" => some { op := .minU, is16BitDst := true, is16BitUnsignedIn := true }
  | "max.u16" => some { op := .maxU, is16BitDst := true, is16BitUnsignedIn := true }
  -- Exact 64-bit low-32-bit homomorphism ops
  | "add.u64" | "add.s64" => some { op := .add, cfgExact32 := true }
  | "sub.u64" | "sub.s64" => some { op := .sub, cfgExact32 := true }
  | "mul.lo.u64" | "mul.lo.s64" => some { op := .mul, cfgExact32 := true }
  | "and.b64" => some { op := .band, cfgExact32 := true }
  | "or.b64"  => some { op := .bor, cfgExact32 := true }
  | "xor.b64" => some { op := .bxor, cfgExact32 := true }
  | "shl.b64" =>
      match srcs[1]?.bind parseIntConst? with
      | some sv => if sv ≥ 0 && sv < 32 then some { op := .shl, cfgExact32 := true } else none
      | none => none
  | _ => none

/-- Strict-allowlist decoder for integer `mad` PTX instructions (`srcs.size == 3`).
    Rejects `.sat`, `.cc`, `.c`, `mad.hi.u16`/`s16`/`u64`/`s64`, and floating-point `mad`. -/
def decodePtxMad? (op : String) (srcs : Array String) : Option PtxDecodedMad :=
  if srcs.size != 3 then none
  else match op with
  | "mad.lo.u32" | "mad.lo.s32" | "mad.lo.u64" | "mad.lo.s64"
  | "mad.wide.u32" | "mad.wide.s32" =>
      some { mulOp := .mul, cfgExact32 := true }
  | "mad.wide.u16" => some { mulOp := .mulWideU16 }
  | "mad.wide.s16" => some { mulOp := .mulWideS16 }
  | "mad.hi.u32"   => some { mulOp := .mulHiU }
  | "mad.hi.s32"   => some { mulOp := .mulHiS }
  | "mad.lo.u16" | "mad.lo.s16" => some { mulOp := .mul, is16BitDst := true }
  | _ => none

/-- Strict-allowlist decoder for integer unary PTX instructions (`srcs.size == 1`). -/
def decodePtxUnOp? (op : String) (srcs : Array String) : Option PtxDecodedUnOp :=
  if srcs.size != 1 then none
  else match op with
  | "brev.b32" => some { op := .brev }
  | "clz.b32"  => some { op := .clz }
  | "popc.b32" => some { op := .popc }
  | "not.b32" | "not.b64" => some { op := .bnot }
  | "neg.s32" | "neg.s64" => some { op := .neg }
  | "abs.s32"  => some { op := .absS }
  | "not.b16"  => some { op := .bnot, is16BitDst := true }
  | "neg.s16"  => some { op := .neg, is16BitDst := true }
  | "abs.s16"  => some { op := .absS, is16BitDst := true, is16BitSextIn := true }
  | _ => none

/-- Strict-allowlist decoder for integer/bit `mov` instructions (`srcs.size == 1`).
    Returns the register bit width (`16`, `32`, or `64`). Rejects float/128-bit/vector `mov`. -/
def decodePtxMov? (op : String) (srcs : Array String) : Option Nat :=
  if srcs.size != 1 then none
  else match op with
  | "mov.b16" | "mov.u16" | "mov.s16" => some 16
  | "mov.b32" | "mov.u32" | "mov.s32" => some 32
  | "mov.b64" | "mov.u64" | "mov.s64" => some 64
  | _ => none

private def intCvtTypeWidth? : String → Option (Nat × Bool)
  | "u8"  => some (8, false)
  | "s8"  => some (8, true)
  | "u16" => some (16, false)
  | "s16" => some (16, true)
  | "u32" => some (32, false)
  | "s32" => some (32, true)
  | "u64" => some (64, false)
  | "s64" => some (64, true)
  | _     => none

/-- Strict-allowlist decoder for exact 3-part integer `cvt.<dtype>.<stype>` (`srcs.size == 1`).
    Rejects `.sat`, rounding modifiers (`.rn`, `.rz`, `.rm`, `.rp`, `.rni`, ...), `.ftz`,
    and all floating-point types. -/
def decodePtxCvt? (op : String) (srcs : Array String) : Option PtxDecodedCvt :=
  if srcs.size != 1 then none
  else match op.splitOn "." with
  | ["cvt", dtype, stype] =>
      match intCvtTypeWidth? dtype, intCvtTypeWidth? stype with
      | some (dw, dSigned), some (sw, sSigned) =>
          let extOp? : Option PtxUnOp :=
            if sw == 8 then some (if sSigned then .sext8 else .zext8)
            else if sw == 16 then some (if sSigned then .sext16 else .zext16)
            else none
          let cfgExact := (dw == 32 || dw == 64) && (sw == 32 || sw == 64)
          some { extOp? := extOp?, dstWidth := dw, dstSigned := dSigned, cfgExact32Ident := cfgExact }
      | _, _ => none
  | _ => none

/-- Strict-allowlist decoder for `.shared` address-space conversion (`cvta.{to.,}shared.{u32,u64}`). -/
def decodePtxCvtaShared? (op : String) (srcs : Array String) : Bool :=
  srcs.size == 1 &&
  (op == "cvta.to.shared.u64" || op == "cvta.to.shared.u32" ||
   op == "cvta.shared.u64" || op == "cvta.shared.u32")

/-- Strict-allowlist decoder for 2-operand integer `setp.<cmp>.<type>` (`parts.length == 3`,
    `srcs.size == 2`). Explicitly rejects 3-operand compound predicate combinators
    (`setp.<cmp>.{and,or,xor}.*`), 64-bit comparisons, and floating-point comparisons. -/
def decodePtxSetp? (op : String) (srcs : Array String) : Option PtxDecodedSetp :=
  if srcs.size != 2 then none
  else match op.splitOn "." with
  | ["setp", cmpS, tyS] =>
      match tyS with
      | "b32" | "b16" =>
          let w := if tyS == "b16" then 16 else 32
          match cmpS with
          | "eq" => some { cmpOp := .eq, signed := false, width := w }
          | "ne" => some { cmpOp := .ne, signed := false, width := w }
          | _ => none
      | "u32" | "u16" =>
          let w := if tyS == "u16" then 16 else 32
          match cmpS with
          | "eq" => some { cmpOp := .eq, signed := false, width := w }
          | "ne" => some { cmpOp := .ne, signed := false, width := w }
          | "lt" | "lo" => some { cmpOp := .lt, signed := false, width := w }
          | "le" | "ls" => some { cmpOp := .le, signed := false, width := w }
          | "gt" | "hi" => some { cmpOp := .gt, signed := false, width := w }
          | "ge" | "hs" => some { cmpOp := .ge, signed := false, width := w }
          | _ => none
      | "s32" | "s16" =>
          let w := if tyS == "s16" then 16 else 32
          match cmpS with
          | "eq" => some { cmpOp := .eq, signed := true, width := w }
          | "ne" => some { cmpOp := .ne, signed := true, width := w }
          | "lt" => some { cmpOp := .lt, signed := true, width := w }
          | "le" => some { cmpOp := .le, signed := true, width := w }
          | "gt" => some { cmpOp := .gt, signed := true, width := w }
          | "ge" => some { cmpOp := .ge, signed := true, width := w }
          | _ => none
      | _ => none
  | _ => none

/-- Strict-allowlist decoder for integer `selp` (`srcs.size == 3`). Returns bit width. -/
def decodePtxSelp? (op : String) (srcs : Array String) : Option Nat :=
  if srcs.size != 3 then none
  else match op with
  | "selp.b16" | "selp.u16" | "selp.s16" => some 16
  | "selp.b32" | "selp.u32" | "selp.s32" => some 32
  | "selp.b64" | "selp.u64" | "selp.s64" => some 64
  | _ => none

/-- Exact `bfe.u32` (rejects signed `bfe.s32` and 64-bit `bfe.{u64,s64}`). -/
@[inline] def isExactPtxBfeU32 (op : String) (srcs : Array String) : Bool :=
  op == "bfe.u32" && srcs.size == 3

/-- Exact `bfi.b32` (rejects 64-bit `bfi.b64`). -/
@[inline] def isExactPtxBfiB32 (op : String) (srcs : Array String) : Bool :=
  op == "bfi.b32" && srcs.size == 4

/-- Exact `lop3.b32` (rejects any non-4-source or modified form). -/
@[inline] def isExactPtxLop3B32 (op : String) (srcs : Array String) : Bool :=
  op == "lop3.b32" && srcs.size == 4

/-- Exact default-mode `prmt.b32` (rejects `.f4e`, `.b4e`, `.rc8`, `.ecl`, `.ecr`, `.rc16`). -/
@[inline] def isExactPtxPrmtB32 (op : String) (srcs : Array String) : Bool :=
  op == "prmt.b32" && srcs.size == 3

/-- Exact 32-bit funnel shift `shf.{r,l}.{wrap,clamp}.b32` -> `(isRight, isWrap)`. -/
def decodePtxShfB32? (op : String) (srcs : Array String) : Option (Bool × Bool) :=
  if srcs.size != 3 then none
  else match op with
  | "shf.r.wrap.b32"  => some (true, true)
  | "shf.r.clamp.b32" => some (true, false)
  | "shf.l.wrap.b32"  => some (false, true)
  | "shf.l.clamp.b32" => some (false, false)
  | _ => none

/-- Exact 32-bit warp shuffle with full-warp membermask check for `shfl.sync.*.b32`. -/
def decodePtxShflB32? (op : String) (srcs : Array String) : Option PtxShflMode :=
  match op with
  | "shfl.sync.bfly.b32" =>
      if srcs.size == 4 && isFullWarpMemberMaskTok srcs[3]! then some .bfly else none
  | "shfl.sync.up.b32" =>
      if srcs.size == 4 && isFullWarpMemberMaskTok srcs[3]! then some .up else none
  | "shfl.sync.down.b32" =>
      if srcs.size == 4 && isFullWarpMemberMaskTok srcs[3]! then some .down else none
  | "shfl.sync.idx.b32" =>
      if srcs.size == 4 && isFullWarpMemberMaskTok srcs[3]! then some .idx else none
  | "shfl.bfly.b32" => if srcs.size == 3 then some .bfly else none
  | "shfl.up.b32"   => if srcs.size == 3 then some .up else none
  | "shfl.down.b32" => if srcs.size == 3 then some .down else none
  | "shfl.idx.b32"  => if srcs.size == 3 then some .idx else none
  | _ => none

/-- Exact `elect.sync` electing lane 0 under a full-warp `0xffffffff` / `-1` member mask. -/
@[inline] def isExactFullWarpElectSync (op : String) (srcs : Array String) : Bool :=
  op == "elect.sync" && srcs.size == 1 && isFullWarpMemberMaskTok srcs[0]!

/-- Strict-allowlist recognizer for explicit per-lane `cp.async.{ca,cg}.shared*` copies. -/
def isCpAsyncSmem (op : String) : Bool :=
  (op.startsWith "cp.async.ca.shared" || op.startsWith "cp.async.cg.shared") &&
  !(op.startsWith "cp.async.bulk") &&
  !(op.startsWith "cp.async.commit") &&
  !(op.startsWith "cp.async.wait") &&
  !(op.startsWith "cp.async.mbarrier")

/-- True for generic-space `ld.*`/`st.*`/`atom.*`/`red.*` without an explicit state-space qualifier. -/
def isGenericMemOp (op : String) : Bool :=
  (op.startsWith "ld." || op.startsWith "st." ||
   op.startsWith "atom." || op.startsWith "red.") &&
  !(hasSub op ".shared" || hasSub op ".global" || hasSub op ".param" ||
    hasSub op ".local" || hasSub op ".const" || hasSub op ".tensor" ||
    hasSub op ".ldu" || op.startsWith "ldmatrix" || op.startsWith "stmatrix" ||
    op.startsWith "st.bulk" || op.startsWith "st.async")

/-- Canonical explicit `.shared` load recognizer (shared across Auditor and CFG emitter). -/
def isExplicitSmemLoad (op : String) : Bool :=
  op.startsWith "ld.shared" || op.startsWith "ld.volatile.shared" ||
  (op.startsWith "ld." && hasSub op ".shared") || op.startsWith "ldmatrix"

/-- Canonical explicit `.shared` store recognizer (shared across Auditor and CFG emitter). -/
def isExplicitSmemStore (op : String) : Bool :=
  op.startsWith "st.shared" || op.startsWith "st.volatile.shared" ||
  (op.startsWith "st." && hasSub op ".shared" && !op.startsWith "st.bulk" && !op.startsWith "st.async") ||
  op.startsWith "stmatrix"

/-- Canonical explicit `.shared` atomic/reduction recognizer (shared across Auditor and CFG emitter). -/
def isExplicitSmemAtomic (op : String) : Bool :=
  (op.startsWith "atom." || op.startsWith "red.") && hasSub op ".shared"

/-- Single canonical classifier for all explicit per-lane shared-memory sites modeled by TileCert.
    Used identically by `Audit.lean` and `CfgEmit.lean` (which also enforces an exact
    site-inventory parity gate). -/
def classifyExplicitSmemOp? (op : String) : Option AccessKind :=
  if isExplicitSmemAtomic op then some .atomic
  else if isExplicitSmemStore op || isCpAsyncSmem op then some .store
  else if isExplicitSmemLoad op then some .load
  else none

/-- True for unmodeled non-per-lane shared-memory bulk/async/WMMA operations that MUST block
    whole-CFG certificate emission so no shared-memory access is silently omitted. -/
def isUnmodeledSmemOpForCfg (op : String) : Bool :=
  op.startsWith "cp.async.bulk" ||
  op.startsWith "st.bulk" ||
  op.startsWith "st.async" ||
  (op.startsWith "wmma.load." && !hasSub op ".global") ||
  (op.startsWith "wmma.store." && !hasSub op ".global")

end TileCert.Isa
