/-
  TileCert/Isa/Ptx/Parse.lean — Native compiled NVPTX and DWARF lineinfo parser.
-/
import TileCert.Isa.Ptx.Semantics

namespace TileCert.Isa

open TileCert.Hardware

/-! ### 3. Native Compiled NVPTX Parser, CFG-Aware Symbolic Slicer & Auditor -/

@[inline] def trimS (s : String) : String := trimStr s
@[inline] def hasSub (s sub : String) : Bool := fastHasSub s sub

/-- Parse an unsigned NVPTX integer literal per NVIDIA PTX ISA §4.5.1:
    - `0x`/`0X` hexadecimal
    - `0b`/`0B` binary
    - leading `0` followed by octal digits `0..7` (e.g., `0100` = `64`; `08`/`09` rejected)
    - decimal (`0` or `[1-9][0-9]*`)
    with optional unsigned `U`/`u` suffix. -/
def parsePtxNat? (s : String) : Option Nat := Id.run do
  let n := s.utf8ByteSize
  let mut b := 0
  let mut e := n
  while b < e && isAsciiWs (fastByteAt s b) do b := b + 1
  while e > b && isAsciiWs (fastByteAt s (e - 1)) do e := e - 1
  if b ≥ e then return none
  -- Optional trailing `U`/`u` unsigned suffix (PTX ISA §4.5.1)
  if e > b + 1 && (fastByteAt s (e - 1) == 85 || fastByteAt s (e - 1) == 117) then
    e := e - 1
  if b + 2 ≤ e && fastByteAt s b == 48 &&
     (fastByteAt s (b + 1) == 120 || fastByteAt s (b + 1) == 88) then
    let mut i := b + 2
    if i ≥ e then return none
    let mut acc : Nat := 0
    while i < e do
      let some d := hexDigitVal? (fastByteAt s i) | return none
      acc := acc * 16 + d
      i := i + 1
    return some acc
  else if b + 2 ≤ e && fastByteAt s b == 48 &&
          (fastByteAt s (b + 1) == 98 || fastByteAt s (b + 1) == 66) then
    let mut i := b + 2
    if i ≥ e then return none
    let mut acc : Nat := 0
    while i < e do
      let ch := fastByteAt s i
      if ch == 48 then acc := acc * 2
      else if ch == 49 then acc := acc * 2 + 1
      else return none
      i := i + 1
    return some acc
  else if b + 1 < e && fastByteAt s b == 48 then
    -- Octal literal `0[0-7]+`
    let mut i := b + 1
    let mut acc : Nat := 0
    while i < e do
      let ch := fastByteAt s i
      if 48 ≤ ch && ch ≤ 55 then
        acc := acc * 8 + (ch - 48).toNat
        i := i + 1
      else return none
    return some acc
  else
    let mut i := b
    let mut acc : Nat := 0
    while i < e do
      let ch := fastByteAt s i
      if 48 ≤ ch && ch ≤ 57 then
        acc := acc * 10 + (ch - 48).toNat
        i := i + 1
      else return none
    return some acc

/-- Parse a signed NVPTX integer literal (supporting hex, binary, octal, and decimal). -/
def parseIntConst? (s : String) : Option Int :=
  let t := trimStr s
  if t.isEmpty then none
  else if fastByteAt t 0 == 45 then
    (parsePtxNat? (fastSlice t 1 t.utf8ByteSize)).map (fun n => -(Int.ofNat n))
  else if fastByteAt t 0 == 43 then
    (parsePtxNat? (fastSlice t 1 t.utf8ByteSize)).map Int.ofNat
  else
    (parsePtxNat? t).map Int.ofNat
@[inline] def splitFirstWsPtx (s : String) : (String × String) := fastSplitFirstWs s
@[inline] def splitPtxOperands (s : String) : List String := (splitDelimitedOps s 123 125 91 93).toList

def splitPtxStmts (line : String) : List String := Id.run do
  let n := line.utf8ByteSize
  let mut out : Array String := #[]
  let mut start := 0
  let mut depth : Nat := 0
  let mut i := 0
  while i < n do
    let b := fastByteAt line i
    if b == 123 then depth := depth + 1
    else if b == 125 then depth := depth - 1
    else if b == 59 && depth == 0 then
      let tok := fastTrimSlice line start i
      if !tok.isEmpty then out := out.push tok
      start := i + 1
    i := i + 1
  let tok := fastTrimSlice line start n
  if !tok.isEmpty then out := out.push tok
  return out.toList

/-- Strip `/* ... */` block comments and `//` line comments from PTX text using zero-`List`
    `ByteArray.copySlice` spans (handles 17 MB+ PTX files in milliseconds). -/
def stripPtxComments (ptx : String) : String := Id.run do
  let bytes := ptx.toUTF8
  let n := bytes.size
  let mut out := ByteArray.emptyWithCapacity n
  let mut spanStart := 0
  let mut i := 0
  let mut inBlock := false
  let mut inLine := false
  while i < n do
    let b := bytes.get! i
    if inBlock then
      if b == 42 && i + 1 < n && bytes.get! (i + 1) == 47 then
        inBlock := false
        out := out.push 32
        i := i + 2
        spanStart := i
      else
        if b == 10 then out := out.push 10
        i := i + 1
    else if inLine then
      if b == 10 then
        inLine := false
        out := out.push 10
        i := i + 1
        spanStart := i
      else
        i := i + 1
    else
      if b == 47 && i + 1 < n && bytes.get! (i + 1) == 42 then
        if i > spanStart then
          out := ByteArray.copySlice bytes spanStart out out.size (i - spanStart) false
        inBlock := true
        i := i + 2
      else if b == 47 && i + 1 < n && bytes.get! (i + 1) == 47 then
        if i > spanStart then
          out := ByteArray.copySlice bytes spanStart out out.size (i - spanStart) false
        inLine := true
        i := i + 2
      else
        i := i + 1
  if !inBlock && !inLine && n > spanStart then
    out := ByteArray.copySlice bytes spanStart out out.size (n - spanStart) false
  return (String.fromUTF8? out).getD ""

def ptxTypeBytes (t : String) : Nat :=
  let s := if t.startsWith "." then (t.drop 1).toString else t
  match s with
  | "b8" | "u8" | "s8" | "e4m3" | "e5m2" | "pred" => 1
  | "b16" | "u16" | "s16" | "f16" | "bf16" => 2
  | "b32" | "u32" | "s32" | "f32" | "tf32" => 4
  | "b64" | "u64" | "s64" | "f64" => 8
  | "b128" | "v4" => 16
  | _ => 4

def ptxAccessBytes (op : String) : Nat :=
  if hasSub op "ldmatrix" || hasSub op "stmatrix" then 16
  else if op.startsWith "atom." || op.startsWith "red." then
    if hasSub op ".b128" then 16
    else if hasSub op ".b64" || hasSub op ".u64" || hasSub op ".s64" || hasSub op ".f64" then 8
    else if hasSub op ".f16x2" || hasSub op ".bf16x2" then 4
    else if hasSub op ".b16" || hasSub op ".u16" || hasSub op ".s16" || hasSub op ".f16" || hasSub op ".bf16" then 2
    else 4
  else if hasSub op ".v8." || hasSub op ".b256" then
    if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" || hasSub op ".b256" then 32
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 16
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 8
    else 32
  else if hasSub op ".v4." then
    if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 32
    else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 16
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 8
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 4
    else 16
  else if hasSub op ".v2." then
    if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 16
    else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 8
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 4
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 2
    else 8
  else if hasSub op ".b128" || hasSub op ".v4.b32" then 16
  else if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 8
  else if hasSub op ".f16x2" || hasSub op ".bf16x2" then 4
  else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 4
  else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 2
  else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 1
  else 4

def accessWidthFromBytes (nb : Nat) : AccessWidth :=
  if nb ≥ 32 then .b256
  else if nb ≥ 16 then .b128
  else if nb == 8 then .b64
  else if nb == 2 then .b16
  else if nb == 1 then .b8
  else .b32

/-- Exact `AccessWidth` for NVPTX shared-memory instructions, preserving `ldmatrix`/`stmatrix`
    `.x1` (1 phase × lanes `0..7`), `.x2` (2 phases × lanes `0..15`), and `.x4` (4 phases × lanes `0..31`)
    so inactive pointer lanes in `.x1`/`.x2` never produce false-positive bank conflicts. -/
def ptxAccessWidth (op : String) : AccessWidth :=
  if hasSub op "ldmatrix" || hasSub op "stmatrix" then
    if hasSub op ".x1" then .ldmatrix_x1
    else if hasSub op ".x2" then .ldmatrix_x2
    else .ldmatrix_x4
  else
    accessWidthFromBytes (ptxAccessBytes op)

def parseAddrBracket (tok : String) : (String × Int) := Id.run do
  let t := trimS tok
  let n0 := t.utf8ByteSize
  let inner :=
    if n0 ≥ 2 && fastByteAt t 0 == 91 && fastByteAt t (n0 - 1) == 93 then
      fastTrimSlice t 1 (n0 - 1)
    else t
  let n := inner.utf8ByteSize
  let mut i := 0
  while i < n && isPtxIdentByte (fastByteAt inner i) do i := i + 1
  let reg := fastSlice inner 0 i
  let rest := fastTrimSlice inner i n
  if rest.isEmpty then return (inner, 0)
  let r0 := fastByteAt rest 0
  if r0 == 43 then
    match parseIntConst? (fastSlice rest 1 rest.utf8ByteSize) with
    | some v => return (reg, v)
    | none => return (inner, 0)
  else if r0 == 45 then
    match parseIntConst? (fastSlice rest 1 rest.utf8ByteSize) with
    | some v => return (reg, -v)
    | none => return (inner, 0)
  else return (inner, 0)

structure RawPtxInst where
  opcode     : String
  dst        : Option String
  srcs       : Array String
  pred       : Option String
  isLabel    : Bool
  label      : String
  raw        : String
  sourceFile : Option String := none
  sourceLine : Option Nat := none
  scopeId    : Nat := 0
  deriving Repr, Inhabited

structure PtxSmemDecl where
  name       : String
  elemBytes  : Nat
  count      : Nat
  totalBytes : Nat
  alignBytes : Nat
  isExtern   : Bool
  baseOffset : Nat := 0
  deriving Repr

def isSmemDeclLine (ln : String) : Bool :=
  let s := trimS ln
  s.startsWith ".shared" || s.startsWith ".extern .shared" ||
  s.startsWith ".visible .shared" || s.startsWith ".weak .shared" ||
  s.startsWith ".common .shared" || s.startsWith ".visible .extern .shared"

def parseSmemDecl? (ln : String) : Option PtxSmemDecl := Id.run do
  let mut s := trimS ln
  if s.endsWith ";" then s := trimS (s.dropEnd 1).toString
  let mut isExt := false
  let mut stripping := true
  while stripping do
    if s.startsWith ".extern" then
      isExt := true
      let (_, rest) := splitFirstWsPtx s
      s := rest
    else if s.startsWith ".visible" || s.startsWith ".weak" || s.startsWith ".common" then
      let (_, rest) := splitFirstWsPtx s
      s := rest
    else
      stripping := false
  if !s.startsWith ".shared" then return none
  let (_, rest0) := splitFirstWsPtx s
  let mut cur := rest0
  let mut alignB := 1
  let mut vecLen := 1
  let mut doneMods := false
  while !doneMods do
    let (tok, rest) := splitFirstWsPtx cur
    if tok == ".align" then
      let (alTok, r2) := splitFirstWsPtx rest
      if let some a := parseNatHexDec? alTok then alignB := a
      cur := r2
    else if tok == ".v2" then
      vecLen := 2; cur := rest
    else if tok == ".v4" then
      vecLen := 4; cur := rest
    else if tok == ".v8" then
      vecLen := 8; cur := rest
    else
      doneMods := true
  let (tyTok, r3) := splitFirstWsPtx cur
  if !tyTok.startsWith "." then return none
  let eb := vecLen * ptxTypeBytes tyTok
  let restName := trimS r3
  if restName.isEmpty then return none
  match restName.splitOn "[" with
  | [nm] =>
      let n := trimS nm
      if n.isEmpty then return none
      if isExt then return some { name := n, elemBytes := eb, count := 0, totalBytes := 0, alignBytes := alignB, isExtern := true }
      return some { name := n, elemBytes := eb, count := 1, totalBytes := eb, alignBytes := alignB, isExtern := false }
  | nm :: cntPart :: _ =>
      let n := trimS nm
      let cntStr := match cntPart.splitOn "]" with | h :: _ => trimS h | [] => ""
      if isExt || cntStr.isEmpty then
        return some { name := n, elemBytes := eb, count := 0, totalBytes := 0, alignBytes := alignB, isExtern := true }
      match parseNatHexDec? cntStr with
      | some c => return some { name := n, elemBytes := eb, count := c, totalBytes := eb * c, alignBytes := alignB, isExtern := false }
      | none => return none
  | _ => return none

def parsePtxFileDirective? (ln : String) : Option (Nat × String) :=
  let s := trimS ln
  let (kw, rest) := splitFirstWsPtx s
  if kw != ".file" then none
  else
    let (idTok, tail) := splitFirstWsPtx rest
    let idClean := if idTok.endsWith "," then trimS (idTok.dropEnd 1).toString else idTok
    match parseNatHexDec? idClean with
    | none => none
    | some fid =>
        match extractQuotedStrings tail with
        | [p] => some (fid, p)
        | dir :: fname :: _ =>
            if dir.isEmpty || fname.startsWith "/" then some (fid, fname)
            else if dir.endsWith "/" then some (fid, dir ++ fname)
            else some (fid, dir ++ "/" ++ fname)
        | [] => none

/-- Parse a PTX `.loc` directive, returning `(primaryFid, primaryLine, inlinedAtFrames)`.
    Handles `.loc <fid> <line> <col>, function_name ..., inlined_at <ufid> <uline> <ucol>`. -/
def parsePtxLocDirective? (ln : String) : Option (Nat × Nat × List (Nat × Nat)) :=
  let s := trimS ln
  let (kw, rest) := splitFirstWsPtx s
  if kw != ".loc" then none
  else
    let cleanTok (t : String) : String :=
      let t1 := if t.endsWith "," || t.endsWith ";" then (t.dropEnd 1).toString else t
      trimS t1
    let (fTok, r1) := splitFirstWsPtx rest
    let (lTok, r2) := splitFirstWsPtx r1
    match parseNatHexDec? (cleanTok fTok), parseNatHexDec? (cleanTok lTok) with
    | some fid, some lineNo =>
        let inlined : List (Nat × Nat) :=
          match r2.splitOn "inlined_at" with
          | [] | [_] => []
          | _ :: tailParts =>
              tailParts.filterMap fun part =>
                let (ufTok, ur1) := splitFirstWsPtx (trimS part)
                let (ulTok, _) := splitFirstWsPtx ur1
                match parseNatHexDec? (cleanTok ufTok), parseNatHexDec? (cleanTok ulTok) with
                | some ufid, some uline => some (ufid, uline)
                | _, _ => none
        some (fid, lineNo, inlined)
    | _, _ => none

/-- True only for genuine CTA-wide synchronizing barrier opcodes (`bar.sync`, `barrier.sync`,
    `barrier.cta.sync`). Explicitly excludes non-blocking `bar.arrive` and per-thread/warp
    `cp.async.wait_group`/`wait_all`, which do NOT synchronize other warps in the CTA. -/
def isCtaBarrierOpcode (op : String) : Bool :=
  op.startsWith "bar.sync" || op.startsWith "barrier.sync" || op.startsWith "barrier.cta.sync"

/-- True iff `ins` is an unconditional, whole-CTA barrier (`bar.sync 0` / `barrier.cta.sync 0` /
    `bar.sync.aligned 0`) with NO thread-count operand (`bar.sync a, b`), NO non-zero named
    barrier ID, and NO predicate guard (`@%p bar.sync`). Partial-CTA or predicated barriers
    must fail closed rather than receive a full-CTA initialization certificate. -/
def isFullCtaBarrierInst (ins : RawPtxInst) : Bool :=
  isCtaBarrierOpcode ins.opcode &&
  ins.pred.isNone &&
  ins.dst.isNone &&
  (ins.srcs.isEmpty || (ins.srcs.size == 1 && trimS ins.srcs[0]! == "0"))

/-- Any barrier or async-wait opcode that inhibits compiler instruction fusion across it. -/
def isBarrierOpcode (op : String) : Bool :=
  isCtaBarrierOpcode op ||
  op.startsWith "bar.arrive" || op.startsWith "barrier.arrive" ||
  op.startsWith "cp.async.wait_all" || op.startsWith "cp.async.wait_group"

def parseEntryName? (ln : String) : Option String :=
  let s0 := trimS ln
  let s :=
    if s0.startsWith ".visible" then (splitFirstWsPtx s0).2
    else if s0.startsWith ".weak" then (splitFirstWsPtx s0).2
    else s0
  if !s.startsWith ".entry" then none
  else
    let (_, rest) := splitFirstWsPtx s
    let nmPart := match rest.splitOn "(" with | h :: _ => trimS h | [] => ""
    if nmPart.isEmpty || !(rest.contains '(') then none else some nmPart

def isNoDstOpcode (op : String) : Bool :=
  let isPureBar :=
    (op.startsWith "bar." || op.startsWith "barrier.") &&
    !(op.startsWith "bar.red.") && !(op.startsWith "barrier.red.") &&
    (op.splitOn "test_wait").length == 1 && (op.splitOn "try_wait").length == 1
  let isPureMbar :=
    op.startsWith "mbarrier." &&
    (op.splitOn "test_wait").length == 1 && (op.splitOn "try_wait").length == 1 &&
    (op.splitOn "pending_count").length == 1 && !(op.startsWith "mbarrier.arrive")
  op.startsWith "st." || op.startsWith "red." || op.startsWith "cp.async" || op.startsWith "bra" ||
  op.startsWith "brx" ||
  isPureBar || op.startsWith "fence." ||
  op.startsWith "membar." || op.startsWith "griddepcontrol." || op == "ret" ||
  op.startsWith "ret." || op == "exit" || op.startsWith "exit." || op == "trap" ||
  op.startsWith "stmatrix" || op.startsWith "wgmma." || isPureMbar ||
  op.startsWith "tcgen05.st" || op.startsWith "tcgen05.alloc" ||
  op.startsWith "tcgen05.dealloc" || op.startsWith "tcgen05.relinquish" ||
  op.startsWith "tcgen05.mma" || op.startsWith "tcgen05.wait" ||
  op.startsWith "tcgen05.fence" || op.startsWith "tcgen05.commit" ||
  op.startsWith "tcgen05.cp"

/-- Check if `stmt` starts with `<label>:` (NOT `::` qualifier, NOT `.directive`). -/
def splitLeadingLabel? (stmt : String) : Option (String × String) := Id.run do
  let n := stmt.utf8ByteSize
  if n == 0 || fastByteAt stmt 0 == 46 then return none
  let mut i := 0
  while i < n && isPtxIdentByte (fastByteAt stmt i) do i := i + 1
  if i == 0 || i ≥ n || fastByteAt stmt i != 58 then return none
  if i + 1 < n && fastByteAt stmt (i + 1) == 58 then return none
  return some (fastSlice stmt 0 i, fastTrimSlice stmt (i + 1) n)

structure ParsedPtxKernel where
  name         : String
  rawLines     : Array String
  insts        : Array RawPtxInst
  labels       : Std.HashMap String Nat
  scopedLabels : Std.HashMap (Nat × String) Nat := {}
  smemDecls    : Std.HashMap String PtxSmemDecl
  staticSmem   : Nat
  minLargeAlign : Option Nat
  ntidX?            : Option Nat := none
  ntidY?            : Option Nat := none
  ntidZ?            : Option Nat := none
  maxThreadsPerCta? : Option Nat := none
  predDecls         : Array String := #[]
  /-- Independent raw-source count of explicit `.shared` load/store/atomic/`ldmatrix`/`stmatrix`/`cp.async`
      opcode tokens scanned directly from the comment-stripped kernel body before statement parsing. -/
  rawSmemOpCount    : Nat := 0
  /-- Independent raw-source count of generic-space `ld.*`/`st.*`/`atom.*`/`red.*` opcode tokens
      (without explicit state-space qualifier) scanned directly from the comment-stripped kernel body. -/
  rawGenericMemOpCount : Nat := 0
  /-- Kernel `.entry` parameter address-space hints parsed from the `.entry (...)` header:
      `"shared"` (`.ptr .shared`), `"nonshared"` (`.ptr .global/.local/.const`), `"generic"`
      (bare `.ptr` without state space), `"plain64"` (plain `.u64/.b64/.s64`), or `"scalar"`. -/
  paramSpaces       : Std.HashMap String String := {}
  /-- Parsed `.branchtargets` jump tables (`label ↦ target labels`) for `brx.idx` CFG edges. -/
  branchTargets     : Std.HashMap String (Array String) := {}
  /-- True if any unrecognized or malformed statement was encountered during parsing (forces
      fail-closed refusal of clean verdicts and whole-CFG/AST certificates). -/
  hasParseError     : Bool := false
  /-- True if any `.reg` declaration binds a bare (non-`%`) identifier (outside canonical NVVM PTX). -/
  hasBareRegDecl    : Bool := false
  /-- True if any inner `{ ... }` scope declares a `.reg` or label (outside canonical NVVM PTX). -/
  hasInnerScopeDecl : Bool := false
  /-- True if non-canonical PTX syntax appeared (multiline/same-line `.loc`/`.file`/`.reqntid`,
      whitespace before label `:`, or unrecognized body `.directive`). -/
  hasNonCanonicalSyntax : Bool := false

/-- Explicit canonical NVVM-emitted PTX subset accepted for whole-CFG Lean 4 certificate emission
    (`ptx_cfg_cert_theorem`). Exotic hand-written PTX constructs (bare non-`%` registers, nested
    scoped `.reg`/label shadowing, multiline or same-line `.loc` tricks, space-before-colon labels,
    unknown directives, or malformed statements) are conservatively rejected at the CFG boundary. -/
def ParsedPtxKernel.inCanonicalCfgSubset (k : ParsedPtxKernel) : Bool :=
  !k.hasParseError && !k.hasBareRegDecl && !k.hasInnerScopeDecl && !k.hasNonCanonicalSyntax

/-- Parse `.reqntid X[, Y[, Z]]` or `.maxntid X[, Y[, Z]]` directive into `(isReq, x, y, z)`.
    Uses full PTX ISA §4.5.1 integer literal decoding (`0x` hex, `0b` binary, `0...` octal, decimal).
    Fails closed (`none`) if any present dimension token fails to parse. -/
def parsePtxNtidDirective? (stmt : String) : Option (Bool × Nat × Nat × Nat) := Id.run do
  let s := trimS stmt
  let (isReq, rest?) : (Bool × Option String) :=
    if s.startsWith ".reqntid" then (true, some (trimS (fastSlice s 8 s.utf8ByteSize)))
    else if s.startsWith ".maxntid" then (false, some (trimS (fastSlice s 8 s.utf8ByteSize)))
    else (false, none)
  let some rest := rest? | return none
  let parts := rest.splitOn ","
  let parseDim (raw : String) : Option Nat :=
    let t := trimS raw
    let (tok, _) := splitFirstWsPtx t
    parsePtxNat? tok
  match parts with
  | xStr :: yStr :: zStr :: _ =>
      match parseDim xStr, parseDim yStr, parseDim zStr with
      | some x, some y, some z => return some (isReq, x, y, z)
      | _, _, _ => return none
  | xStr :: yStr :: [] =>
      match parseDim xStr, parseDim yStr with
      | some x, some y => return some (isReq, x, y, 1)
      | _, _ => return none
  | xStr :: [] =>
      match parseDim xStr with
      | some x => return some (isReq, x, 1, 1)
      | none => return none
  | [] => return none

def resolvePtxLabel? (k : ParsedPtxKernel) (fromPc : Nat) (lbl : String) : Option Nat :=
  let sc := if fromPc < k.insts.size then k.insts[fromPc]!.scopeId else 0
  if sc > 0 then
    match k.scopedLabels[(sc, lbl)]? with
    | some pc => some pc
    | none => k.labels[lbl]?
  else
    k.labels[lbl]?

/-- Parse `.reg` declaration entries into `(baseName, rangeCount?)` where `rangeCount? = some N`
    for parameterized register ranges `%r<N>`, `%r <N>`, or bare `r<N>` (handling arbitrary
    whitespace around `<`/`>`, stems ending in digits `%r1<4>`, and bare non-`%` register names). -/
private def parseRegDeclEntries (stmt : String) : Array (String × Option Nat) := Id.run do
  let mut out : Array (String × Option Nat) := #[]
  let cleaned := stmt
    |>.replace ";" " " |>.replace "," " "
    |>.replace "\t" " " |>.replace "\r" " " |>.replace "\n" " "
    |>.replace "<" " < " |>.replace ">" " > "
  let toks := ((cleaned.splitOn " ").filter (fun t => !(trimS t).isEmpty)).toArray
  let mut i : Nat := 0
  while i < toks.size do
    let t := trimS toks[i]!
    if t == ".align" then
      i := i + 2
      continue
    if t.isEmpty || t.startsWith "." || t == "<" || t == ">" then
      i := i + 1
      continue
    let b0 := fastByteAt t 0
    -- Accept `%`-prefixed and bare PTX register identifiers (`[A-Za-z_%$]...`, never numeric literals)
    let isRegStart := b0 == 37 || b0 == 36 || b0 == 95 || (65 ≤ b0 && b0 ≤ 90) || (97 ≤ b0 && b0 ≤ 122)
    if isRegStart then
      let base := if hasSub t "[" then (t.splitOn "[").headD t else t
      if !base.isEmpty then
        if i + 2 < toks.size && toks[i + 1]! == "<" then
          let cnt? := parsePtxNat? toks[i + 2]!
          out := out.push (base, some (cnt?.getD 1000000))
          i := i + 3
          if i < toks.size && toks[i]! == ">" then i := i + 1
          continue
        else
          out := out.push (base, none)
    i := i + 1
  return out

/-- Independent raw-token counter for explicit shared-memory memory opcodes in a comment-stripped
    kernel body (skipping string literals `"..."`). Cross-checked by `CfgEmit.lean`'s site-inventory
    parity gate so any parser statement drop or brace-boundary omission immediately refuses CFG emission. -/
private def countRawPtxSmemOps (bodyText : String) : Nat := Id.run do
  let n := bodyText.utf8ByteSize
  let mut cnt : Nat := 0
  let mut i : Nat := 0
  let mut inStr : Bool := false
  while i < n do
    let b := fastByteAt bodyText i
    if inStr then
      if b == 92 && i + 1 < n then i := i + 2
      else
        if b == 34 then inStr := false
        i := i + 1
    else if b == 34 then
      inStr := true
      i := i + 1
    else if isPtxIdentByte b then
      let start := i
      i := i + 1
      while i < n && (isPtxIdentByte (fastByteAt bodyText i) || fastByteAt bodyText i == 58) do
        i := i + 1
      -- Strip any trailing single `:` from labels
      let mut e := i
      if e > start && fastByteAt bodyText (e - 1) == 58 then e := e - 1
      let tok := fastSlice bodyText start e
      let isExplicit :=
        ((tok.startsWith "ld." || tok.startsWith "st." || tok.startsWith "atom." || tok.startsWith "red.") &&
          fastHasSub tok ".shared" && !tok.startsWith "st.bulk" && !tok.startsWith "st.async") ||
        tok.startsWith "ldmatrix" || tok.startsWith "stmatrix" ||
        ((tok.startsWith "cp.async.ca.shared" || tok.startsWith "cp.async.cg.shared") &&
          !tok.startsWith "cp.async.bulk" && !tok.startsWith "cp.async.commit" &&
          !tok.startsWith "cp.async.wait" && !tok.startsWith "cp.async.mbarrier")
      if isExplicit then
        cnt := cnt + 1
    else
      i := i + 1
  return cnt

/-- Independent raw-token counter for generic-space memory opcodes (`ld.*`/`st.*`/`atom.*`/`red.*`
    without an explicit state-space qualifier) in a comment-stripped kernel body. Cross-checked
    by `CfgEmit.lean` so no generic memory op can be dropped before provenance classification. -/
private def countRawPtxGenericMemOps (bodyText : String) : Nat := Id.run do
  let n := bodyText.utf8ByteSize
  let mut cnt : Nat := 0
  let mut i : Nat := 0
  let mut inStr : Bool := false
  while i < n do
    let b := fastByteAt bodyText i
    if inStr then
      if b == 92 && i + 1 < n then i := i + 2
      else
        if b == 34 then inStr := false
        i := i + 1
    else if b == 34 then
      inStr := true
      i := i + 1
    else if isPtxIdentByte b then
      let start := i
      i := i + 1
      while i < n && (isPtxIdentByte (fastByteAt bodyText i) || fastByteAt bodyText i == 58) do
        i := i + 1
      let mut e := i
      if e > start && fastByteAt bodyText (e - 1) == 58 then e := e - 1
      let tok := fastSlice bodyText start e
      let isGen :=
        (tok.startsWith "ld." || tok.startsWith "st." ||
         tok.startsWith "atom." || tok.startsWith "red.") &&
        !(fastHasSub tok ".shared" || fastHasSub tok ".global" || fastHasSub tok ".param" ||
          fastHasSub tok ".local" || fastHasSub tok ".const" || fastHasSub tok ".tensor" ||
          fastHasSub tok ".ldu" || tok.startsWith "ldmatrix" || tok.startsWith "stmatrix" ||
          tok.startsWith "st.bulk" || tok.startsWith "st.async")
      if isGen then
        cnt := cnt + 1
    else
      i := i + 1
  return cnt

private def rewriteSingleScopedReg (regScopes : Array (Std.HashMap String (String × Option Nat)))
    (ident : String) : String := Id.run do
  let n := ident.utf8ByteSize
  if n == 0 then return ident
  let b0 := fastByteAt ident 0
  if 48 ≤ b0 && b0 ≤ 57 then return ident
  -- Precompute earliest trailing digit index so stems ending in digits (`%r1<4>` vs `%r<16>`)
  -- are checked at every valid split `k ∈ [dStart .. n - 1]` against the declared bound `cnt`.
  let mut dStart := n
  while dStart > 1 do
    let b := fastByteAt ident (dStart - 1)
    if 48 ≤ b && b ≤ 57 then dStart := dStart - 1 else break
  let mut idx := regScopes.size
  while idx > 0 do
    idx := idx - 1
    let m := regScopes[idx]!
    if let some (renamed, none) := m[ident]? then
      return renamed
    if dStart < n then
      let mut splitK := n
      while splitK > dStart do
        splitK := splitK - 1
        let stem := fastSlice ident 0 splitK
        if let some (renamedBase, some cnt) := m[stem]? then
          let suf := fastSlice ident splitK n
          -- Reject leading-zero mismatches like `%r01` matching `%r<4>` (`01` ≠ `1`)
          let validNum := suf.utf8ByteSize == 1 || fastByteAt suf 0 != 48
          if validNum then
            if let some num := suf.toNat? then
              if num < cnt then
                return renamedBase ++ suf
  return ident

private def rewriteScopedRegTok (regScopes : Array (Std.HashMap String (String × Option Nat)))
    (tok0 : String) : String := Id.run do
  let t := trimS tok0
  if t.isEmpty then return tok0
  if t.startsWith "@!" then
    return "@!" ++ rewriteSingleScopedReg regScopes (fastSlice t 2 t.utf8ByteSize)
  if t.startsWith "@" then
    return "@" ++ rewriteSingleScopedReg regScopes (fastSlice t 1 t.utf8ByteSize)
  if t.startsWith "[" && t.endsWith "]" then
    let inner := trimS (fastSlice t 1 (t.utf8ByteSize - 1))
    -- Handle `[%reg+off]` or `[%reg-off]` or `[%reg]`
    let mut splitIdx? : Option Nat := none
    for i in [1:inner.utf8ByteSize] do
      let b := fastByteAt inner i
      if b == 43 || b == 45 then
        splitIdx? := some i
        break
    match splitIdx? with
    | some si =>
        let base := trimS (fastSlice inner 0 si)
        let rest := fastSlice inner si inner.utf8ByteSize
        return "[" ++ rewriteSingleScopedReg regScopes base ++ rest ++ "]"
    | none =>
        return "[" ++ rewriteSingleScopedReg regScopes inner ++ "]"
  if t.startsWith "{" && t.endsWith "}" then
    let inner := fastSlice t 1 (t.utf8ByteSize - 1)
    let parts := (inner.splitOn ",").map (fun e => rewriteSingleScopedReg regScopes (trimS e))
    return "{" ++ String.intercalate "," parts ++ "}"
  if t.contains '|' then
    let parts := (t.splitOn "|").map (fun e => rewriteSingleScopedReg regScopes (trimS e))
    return String.intercalate "|" parts
  return rewriteSingleScopedReg regScopes t

private def hasTrailingStmtAfterSemi (s : String) : Bool := Id.run do
  let n := s.utf8ByteSize
  let mut sawSemi := false
  for i in [0:n] do
    let b := fastByteAt s i
    if !sawSemi then
      if b == 59 then sawSemi := true
    else
      if !isAsciiWs b then return true
  return false

/-- True if byte `b` starts a PTX line-delimited directive (`.loc`, `.file`, `.reqntid`, `.maxntid`)
    at offset `pos` in `body`. These directives terminate at `\n` (or `;` if present before `\n`). -/
private def isLineDirectiveAt (body : String) (pos : Nat) : Bool :=
  let n := body.utf8ByteSize
  let checkKw (kw : String) : Bool :=
    let kn := kw.utf8ByteSize
    if pos + kn > n then false
    else
      let ok := fastSlice body pos (pos + kn) == kw
      ok && (pos + kn == n || isAsciiWs (fastByteAt body (pos + kn)))
  fastByteAt body pos == 46 &&
    (checkKw ".loc" || checkKw ".file" || checkKw ".reqntid" || checkKw ".maxntid")

def parsePtxKernelBody (name : String) (rawLines : Array String)
    (globalSmem : Std.HashMap String PtxSmemDecl)
    (fileTable0 : Std.HashMap Nat String := {})
    (paramSpaces : Std.HashMap String String := {}) : ParsedPtxKernel := Id.run do
  let mut insts : Array RawPtxInst := Array.mkEmpty (rawLines.size / 2 + 8)
  let mut labels : Std.HashMap String Nat := {}
  let mut scopedLabels : Std.HashMap (Nat × String) Nat := {}
  let mut scopeStack : Array Nat := #[0]
  let mut regScopes : Array (Std.HashMap String (String × Option Nat)) := #[{}]
  let mut hasInnerRegRenames : Nat := 0
  let mut nextScopeId : Nat := 1
  let mut nextRegUid : Nat := 0
  let mut hasParseError : Bool := false
  let mut hasBareRegDecl : Bool := false
  let mut hasInnerScopeDecl : Bool := false
  let mut hasNonCanonicalSyntax : Bool := false
  let mut branchTargets : Std.HashMap String (Array String) := {}
  let mut lastLabel? : Option String := none
  let mut smemDecls : Std.HashMap String PtxSmemDecl := {}
  let mut nextOff : Nat := 0
  for (k, d) in globalSmem.toList do
    if !d.isExtern then
      let d' := { d with baseOffset := nextOff }
      smemDecls := smemDecls.insert k d'
      nextOff := ((nextOff + max d.totalBytes 16 + 127) / 128) * 128
    else
      smemDecls := smemDecls.insert k d

  let mut localStaticSmem : Nat := 0
  let mut minLargeAlign : Option Nat := none
  let mut ntidX? : Option Nat := none
  let mut ntidY? : Option Nat := none
  let mut ntidZ? : Option Nat := none
  let mut maxThreadsPerCta? : Option Nat := none
  let mut predDecls : Array String := #[]
  let mut fileTable := fileTable0
  let mut isLibCache : Std.HashMap Nat Bool := {}
  for (fid, fpath) in fileTable0.toList do
    isLibCache := isLibCache.insert fid (TileCert.Isa.isLibraryOrHeaderPath fpath)
  let mut curFile? : Option String := none
  let mut curLine? : Option Nat := none

  -- Join comment-stripped body lines into a single stream so predicates, instructions, and
  -- lexical `{ ... }` blocks spanning arbitrary newlines/whitespace/same-line braces parse faithfully.
  let bodyText := String.intercalate "\n" rawLines.toList
  let rawSmemOpCount := countRawPtxSmemOps bodyText
  let rawGenericMemOpCount := countRawPtxGenericMemOps bodyText
  let bn := bodyText.utf8ByteSize
  -- Compute a collision-proof fresh alpha-rename prefix not occurring anywhere in `bodyText`
  let mut salt : Nat := 0
  while fastHasSub bodyText s!"__tc{salt}_" do
    salt := salt + 1
  let scopePrefix := s!"%__tc{salt}_sc"
  let mut pos : Nat := 0

  let skipAllWs (p0 : Nat) : Nat := Id.run do
    let mut p := p0
    while p < bn && isAsciiWs (fastByteAt bodyText p) do
      p := p + 1
    return p

  let readIntTokAt (p0 : Nat) : Option Nat := Id.run do
    let p := skipAllWs p0
    let mut e := p
    while e < bn && isPtxIdentByte (fastByteAt bodyText e) do e := e + 1
    if e > p && (parsePtxNat? (fastSlice bodyText p e)).isSome then return some e
    return none

  let readQuotedAt (p0 : Nat) : Option Nat := Id.run do
    let p := skipAllWs p0
    if p ≥ bn || fastByteAt bodyText p != 34 then return none
    let mut e := p + 1
    while e < bn do
      let b := fastByteAt bodyText e
      if b == 92 && e + 1 < bn then e := e + 2
      else if b == 34 then return some (e + 1)
      else e := e + 1
    return some e

  -- Grammar-bounded scanner for `.loc`, `.file`, `.reqntid`, `.maxntid` across arbitrary
  -- whitespace (including newlines, e.g. `.loc 1\n 2 0\n shl.b32 ...;`) so neither same-line
  -- nor multiline directives ever consume or corrupt a following instruction.
  let scanDirectiveEnd (startPos : Nat) : Nat := Id.run do
    let mut p := startPos
    while p < bn && (isPtxIdentByte (fastByteAt bodyText p) || fastByteAt bodyText p == 46) do
      p := p + 1
    let kw := fastSlice bodyText startPos p
    if kw == ".loc" then
      -- `.loc <fid> <line> <col> [, function_name <sym>[+<off>] | , inlined_at <f> <l> <c>]*`
      for _ in [0:3] do
        match readIntTokAt p with
        | some p' => p := p'
        | none => break
      let mut more := true
      while more do
        let pComma := skipAllWs p
        if pComma < bn && fastByteAt bodyText pComma == 44 then
          let pKw := skipAllWs (pComma + 1)
          let mut pKwEnd := pKw
          while pKwEnd < bn && isPtxIdentByte (fastByteAt bodyText pKwEnd) do pKwEnd := pKwEnd + 1
          let subKw := fastSlice bodyText pKw pKwEnd
          if subKw == "function_name" then
            let pSym := skipAllWs pKwEnd
            let mut pSymEnd := pSym
            while pSymEnd < bn && (isPtxIdentByte (fastByteAt bodyText pSymEnd) || fastByteAt bodyText pSymEnd == 46) do
              pSymEnd := pSymEnd + 1
            if pSymEnd > pSym then
              p := pSymEnd
              let pPlus := skipAllWs p
              if pPlus < bn && fastByteAt bodyText pPlus == 43 then
                if let some pOff := readIntTokAt (pPlus + 1) then p := pOff
            else more := false
          else if subKw == "inlined_at" then
            let mut q := pKwEnd
            let mut ok3 := true
            for _ in [0:3] do
              match readIntTokAt q with
              | some q' => q := q'
              | none => ok3 := false
            if ok3 then p := q else more := false
          else
            more := false
        else
          more := false
      return p
    else if kw == ".file" then
      -- `.file <fid> "<path>" [, <size>, <mtime>]`
      if let some p1 := readIntTokAt p then p := p1
      if let some p2 := readQuotedAt p then p := p2
      for _ in [0:2] do
        let pC := skipAllWs p
        if pC < bn && fastByteAt bodyText pC == 44 then
          if let some pN := readIntTokAt (pC + 1) then p := pN else break
        else break
      return p
    else
      -- `.reqntid` / `.maxntid <x> [, <y> [, <z>]]`
      if let some p1 := readIntTokAt p then p := p1
      for _ in [0:2] do
        let pC := skipAllWs p
        if pC < bn && fastByteAt bodyText pC == 44 then
          if let some pN := readIntTokAt (pC + 1) then p := pN else break
        else break
      return p

  let splitOpcodeAndTail (s : String) : String × String := Id.run do
    let n := s.utf8ByteSize
    let mut i := 0
    while i < n do
      let b := fastByteAt s i
      if isAsciiWs b || b == 123 || b == 91 then break
      i := i + 1
    return (fastSlice s 0 i, fastTrimSlice s i n)

  while pos < bn do
    -- Skip leading ASCII whitespace (space, tab, CR, LF)
    while pos < bn && isAsciiWs (fastByteAt bodyText pos) do
      pos := pos + 1
    if pos ≥ bn then break
    let b0 := fastByteAt bodyText pos
    -- Statement-start `{` opens a lexical scope block
    if b0 == 123 then
      scopeStack := scopeStack.push nextScopeId
      regScopes := regScopes.push {}
      nextScopeId := nextScopeId + 1
      pos := pos + 1
      continue
    -- Statement-start `}` closes a lexical scope block
    if b0 == 125 then
      if scopeStack.size > 1 then
        scopeStack := scopeStack.pop
        if let some topM := regScopes.back? then
          if !topM.isEmpty && hasInnerRegRenames > 0 then hasInnerRegRenames := hasInnerRegRenames - 1
        regScopes := regScopes.pop
      pos := pos + 1
      continue
    -- Stray `;`
    if b0 == 59 then
      pos := pos + 1
      continue
    let curScope := scopeStack.back?.getD 0
    -- Grammar-bounded directives (`.loc`, `.file`, `.reqntid`, `.maxntid`):
    -- never consume trailing instructions appearing on the same physical line!
    if isLineDirectiveAt bodyText pos then
      let start := pos
      pos := scanDirectiveEnd start
      let rawSlice := fastSlice bodyText start pos
      if rawSlice.contains '\n' then
        hasNonCanonicalSyntax := true
      -- Check if a non-whitespace token follows on the same physical line before `\n` (ignoring optional `;`)
      let mut checkP := pos
      if checkP < bn && fastByteAt bodyText checkP == 59 then checkP := checkP + 1
      while checkP < bn do
        let cb := fastByteAt bodyText checkP
        if cb == 10 then break
        else if cb == 32 || cb == 9 || cb == 13 then checkP := checkP + 1
        else
          hasNonCanonicalSyntax := true
          break
      let stmt := (fastTrimSlice bodyText start pos).replace "\n" " " |>.replace "\r" " "
      if pos < bn && fastByteAt bodyText pos == 59 then
        pos := pos + 1
      if stmt.startsWith ".reqntid" || stmt.startsWith ".maxntid" then
        if let some (isReq, nx, ny, nz) := parsePtxNtidDirective? stmt then
          let total := min 1024 (max 1 (nx * max 1 ny * max 1 nz))
          maxThreadsPerCta? := some total
          if isReq then
            ntidX? := some nx
            ntidY? := some ny
            ntidZ? := some nz
      else if stmt.startsWith ".file" then
        if let some (fid, fpath) := parsePtxFileDirective? stmt then
          fileTable := fileTable.insert fid fpath
          isLibCache := isLibCache.insert fid (TileCert.Isa.isLibraryOrHeaderPath fpath)
      else if stmt.startsWith ".loc" then
        if let some (fid, lno, inlined) := parsePtxLocDirective? stmt then
          let pf? := fileTable[fid]?
          let primaryIsLib := isLibCache.getD fid true
          let userLoc? :=
            if primaryIsLib || pf?.isNone then
              inlined.findSome? fun (ufid, uline) =>
                if !(isLibCache.getD ufid true) then
                  (fileTable[ufid]?).map (fun uf => (uf, uline))
                else none
            else none
          match userLoc? with
          | some (uf, ul) =>
              curFile? := some uf
              curLine? := some ul
          | none =>
              curFile? := pf?
              curLine? := some lno
      continue

    -- Check for a leading label `ident:` (with optional whitespace before `:`, e.g. `L :`)
    -- at statement start (never mistaking PTX 8.x `::` qualifiers)
    if b0 != 46 && b0 != 64 && b0 != 37 && isPtxIdentByte b0 then
      let mut li := pos
      while li < bn && isPtxIdentByte (fastByteAt bodyText li) do
        li := li + 1
      let colonPos := skipAllWs li
      if li > pos && colonPos < bn && fastByteAt bodyText colonPos == 58 &&
         !(colonPos + 1 < bn && fastByteAt bodyText (colonPos + 1) == 58) then
        if colonPos > li then
          hasNonCanonicalSyntax := true
        let lbl := fastSlice bodyText pos li
        if curScope > 0 then
          hasInnerScopeDecl := true
          scopedLabels := scopedLabels.insert (curScope, lbl) insts.size
        else
          labels := labels.insert lbl insts.size
        insts := insts.push {
          opcode := "LABEL", dst := none, srcs := #[], pred := none,
          isLabel := true, label := lbl, raw := lbl ++ ":",
          sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
        }
        lastLabel? := some lbl
        pos := colonPos + 1
        continue

    -- Scan one complete semicolon-terminated statement across arbitrary newlines,
    -- respecting nested operand/initializer `{ ... }` and string literals `"..."`.
    let stmtStart := pos
    let mut innerBraces : Nat := 0
    let mut inStr : Bool := false
    while pos < bn do
      let b := fastByteAt bodyText pos
      if inStr then
        if b == 92 && pos + 1 < bn then pos := pos + 2
        else
          if b == 34 then inStr := false
          pos := pos + 1
      else if b == 34 then
        inStr := true; pos := pos + 1
      else if b == 123 then
        innerBraces := innerBraces + 1; pos := pos + 1
      else if b == 125 then
        if innerBraces > 0 then
          innerBraces := innerBraces - 1; pos := pos + 1
        else
          -- Unterminated statement right before lexical block `}`; stop before `}` so outer loop pops scope
          break
      else if b == 59 && innerBraces == 0 then
        break
      else
        pos := pos + 1
    let mut stmt := fastTrimSlice bodyText stmtStart pos
    if pos < bn && fastByteAt bodyText pos == 59 then
      pos := pos + 1
    if stmt.isEmpty then continue

    if fastByteAt stmt 0 == 46 then
      if stmt.startsWith ".branchtargets" then
        if let some jtLbl := lastLabel? then
          let rest := trimS (fastSlice stmt 14 stmt.utf8ByteSize)
          let tgts := ((rest.splitOn ",").filterMap fun t =>
            let s := trimS t
            if s.isEmpty then none else some s).toArray
          branchTargets := branchTargets.insert jtLbl tgts
        lastLabel? := none
        continue
      lastLabel? := none
      if stmt.startsWith ".reg" then
        let isPred := fastHasSub stmt ".pred"
        let entries := parseRegDeclEntries stmt
        if curScope > 0 && !entries.isEmpty then
          hasInnerScopeDecl := true
          let topIdx := regScopes.size - 1
          let wasEmpty := regScopes[topIdx]!.isEmpty
          let mut topM := regScopes[topIdx]!
          for (base, cnt?) in entries do
            if !base.startsWith "%" then hasBareRegDecl := true
            let uid := nextRegUid
            nextRegUid := nextRegUid + 1
            let bareBase := if base.startsWith "%" then (base.drop 1).toString else base
            -- Distinct monotonic `uid` per declaration guarantees injectivity even when
            -- distinct legal spellings share a stem (e.g. `.reg .b32 tmp, %tmp;`).
            let scopedName := s!"{scopePrefix}{curScope}_{uid}_{bareBase}"
            topM := topM.insert base (scopedName, cnt?)
            if isPred && !predDecls.contains scopedName then
              predDecls := predDecls.push scopedName
          regScopes := regScopes.set! topIdx topM
          if wasEmpty && !topM.isEmpty then
            hasInnerRegRenames := hasInnerRegRenames + 1
        else if !entries.isEmpty then
          -- Scope 0: alpha-rename bare (non-`%`) registers to collision-free `%`-prefixed names
          -- with a unique monotonic `uid` so downstream passes never confuse bare registers with
          -- symbols or collide them with `%`-prefixed declarations.
          let wasEmpty := regScopes[0]!.isEmpty
          let mut topM := regScopes[0]!
          for (base, cnt?) in entries do
            if !base.startsWith "%" then
              hasBareRegDecl := true
              let uid := nextRegUid
              nextRegUid := nextRegUid + 1
              let scopedName := s!"{scopePrefix}0_{uid}_{base}"
              topM := topM.insert base (scopedName, cnt?)
              if isPred && !predDecls.contains scopedName then
                predDecls := predDecls.push scopedName
            else if isPred && !predDecls.contains base then
              predDecls := predDecls.push base
          regScopes := regScopes.set! 0 topM
          if wasEmpty && !topM.isEmpty then
            hasInnerRegRenames := hasInnerRegRenames + 1
        continue
      if isSmemDeclLine stmt then
        if let some d := parseSmemDecl? stmt then
          if !d.isExtern then
            let d' := { d with baseOffset := nextOff }
            smemDecls := smemDecls.insert d.name d'
            nextOff := ((nextOff + max d.totalBytes 16 + 127) / 128) * 128
            localStaticSmem := localStaticSmem + d.totalBytes
            if d.totalBytes ≥ 128 then
              minLargeAlign := some (match minLargeAlign with | some m => min m d.alignBytes | none => d.alignBytes)
          else
            smemDecls := smemDecls.insert d.name d
        continue
      if !(stmt.startsWith ".pragma" || stmt.startsWith ".local" || stmt.startsWith ".const" || stmt.startsWith ".param") then
        hasNonCanonicalSyntax := true
      continue

    let mut pred? : Option String := none
    if fastByteAt stmt 0 == 64 then
      -- Handle `@%p1`, `@!%p1`, `@ %p1`, and `@ ! %p1` per PTX ISA whitespace rules
      let sn := stmt.utf8ByteSize
      let mut pi := 1
      while pi < sn && isAsciiWs (fastByteAt stmt pi) do pi := pi + 1
      let mut isNeg := false
      if pi < sn && fastByteAt stmt pi == 33 then
        isNeg := true
        pi := pi + 1
        while pi < sn && isAsciiWs (fastByteAt stmt pi) do pi := pi + 1
      let pStart := pi
      while pi < sn && !isAsciiWs (fastByteAt stmt pi) do pi := pi + 1
      let pReg := fastSlice stmt pStart pi
      let rest := fastTrimSlice stmt pi sn
      if !pReg.isEmpty && !rest.isEmpty then
        pred? := some ((if isNeg then "@!" else "@") ++ pReg)
        stmt := rest
    let (op, tail) := splitOpcodeAndTail stmt
    if op.isEmpty then continue
    let op0 := fastByteAt op 0
    let validOpStart :=
      (65 ≤ op0 && op0 ≤ 90) || (97 ≤ op0 && op0 ≤ 122) || op0 == 95 || op0 == 36
    if !validOpStart then
      hasParseError := true
      continue
    lastLabel? := none
    let opsRaw := (splitPtxOperands tail).toArray
    let (predFin, ops) :=
      if hasInnerRegRenames > 0 then
        let opsRen := opsRaw.mapIdx fun oi tok =>
          if (op.startsWith "bra" && oi == 0) || (op.startsWith "brx" && oi == 1) then tok
          else rewriteScopedRegTok regScopes tok
        (pred?.map (rewriteScopedRegTok regScopes), opsRen)
      else (pred?, opsRaw)
    if isNoDstOpcode op then
      insts := insts.push {
        opcode := op, dst := none, srcs := ops, pred := predFin,
        isLabel := false, label := "", raw := stmt,
        sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
      }
    else
      let dst := ops[0]?
      let srcs := if ops.size > 1 then ops.extract 1 ops.size else #[]
      insts := insts.push {
        opcode := op, dst := dst, srcs := srcs, pred := predFin,
        isLabel := false, label := "", raw := stmt,
        sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
      }

  -- Include module-scope static `.shared` declarations referenced by this kernel
  for (gnm, gd) in globalSmem.toList do
    if !gd.isExtern && gd.totalBytes > 0 then
      let referenced := insts.any (fun ins =>
        !ins.isLabel && (ins.srcs.any (fun s => hasSub s gnm) || hasSub ins.raw gnm))
      if referenced then
        localStaticSmem := localStaticSmem + gd.totalBytes
        if gd.totalBytes ≥ 128 then
          minLargeAlign := some (match minLargeAlign with | some m => min m gd.alignBytes | none => gd.alignBytes)

  return {
    name := name, rawLines := rawLines, insts := insts, labels := labels,
    scopedLabels := scopedLabels,
    smemDecls := smemDecls, staticSmem := localStaticSmem, minLargeAlign := minLargeAlign,
    ntidX? := ntidX?, ntidY? := ntidY?, ntidZ? := ntidZ?, maxThreadsPerCta? := maxThreadsPerCta?,
    predDecls := predDecls, rawSmemOpCount := rawSmemOpCount,
    rawGenericMemOpCount := rawGenericMemOpCount, paramSpaces := paramSpaces,
    branchTargets := branchTargets,
    hasParseError := hasParseError, hasBareRegDecl := hasBareRegDecl,
    hasInnerScopeDecl := hasInnerScopeDecl, hasNonCanonicalSyntax := hasNonCanonicalSyntax
  }

/-- Parse `.entry (...)` parameter declarations into `paramName ↦ spaceClass`:
    - `"shared"` for `.ptr .shared`
    - `"nonshared"` for `.ptr .global` / `.ptr .local` / `.ptr .const`
    - `"generic"` for bare `.ptr` without state space or `.b8[...]` by-value structs
    - `"plain64"` for plain `.u64` / `.b64` / `.s64` (standard host global pointers or 64-bit ints)
    - `"scalar"` for 8/16/32-bit scalar parameters. -/
private def parseHeaderParamSpaces (hdrRaw : String) : Std.HashMap String String := Id.run do
  let hdr := hdrRaw.replace "\r" " " |>.replace "\n" " " |>.replace "\t" " "
  let n := hdr.utf8ByteSize
  let mut lp : Option Nat := none
  let mut rp : Option Nat := none
  let mut depth : Int := 0
  let mut i : Nat := 0
  while i < n do
    let b := fastByteAt hdr i
    if b == 40 then
      if lp.isNone then lp := some i
      depth := depth + 1
    else if b == 41 then
      if depth > 0 then
        depth := depth - 1
        if depth == 0 && lp.isSome then
          rp := some i
          break
    i := i + 1
  let (some lIdx, some rIdx) := (lp, rp) | return {}
  let inner := fastSlice hdr (lIdx + 1) rIdx
  let mut out : Std.HashMap String String := {}
  for clauseRaw in inner.splitOn "," do
    let clause := trimS clauseRaw
    if clause.isEmpty then continue
    let toks := (clause.splitOn " ").filter (fun t => !(trimS t).isEmpty) |>.map trimS
    if toks.isEmpty then continue
    let lastTok := toks.getLast!
    let pname := match lastTok.splitOn "[" with | h :: _ => trimS h | [] => lastTok
    if pname.isEmpty || pname.startsWith "." then continue
    let hasPtr := toks.any (· == ".ptr")
    let hasShared := toks.any (· == ".shared")
    let hasNonSharedSpace := toks.any (fun t => t == ".global" || t == ".local" || t == ".const")
    let has64 := toks.any (fun t => t == ".u64" || t == ".b64" || t == ".s64")
    let hasArray := fastHasSub lastTok "["
    let cls :=
      if hasPtr then
        if hasShared then "shared"
        else if hasNonSharedSpace then "nonshared"
        else "generic"
      else if hasArray then "generic"
      else if has64 then "plain64"
      else "scalar"
    out := out.insert pname cls
  return out

/-- Extract `.reqntid` / `.maxntid` directives from a normalized (single-line) `.entry` header. -/
private def extractHeaderNtidDirectives (hdrRaw : String) : Array String := Id.run do
  let hdr := hdrRaw.replace "\r" " " |>.replace "\n" " " |>.replace "\t" " "
  let n := hdr.utf8ByteSize
  let mut out : Array String := #[]
  for kw in [".reqntid", ".maxntid"] do
    let kn := kw.utf8ByteSize
    let mut i : Nat := 0
    while i + kn ≤ n do
      if fastByteAt hdr i == 46 && fastSlice hdr i (i + kn) == kw &&
         (i + kn == n || isAsciiWs (fastByteAt hdr (i + kn))) then
        let mut j := i + kn
        while j < n && fastByteAt hdr j != 46 && fastByteAt hdr j != 123 && fastByteAt hdr j != 59 do
          j := j + 1
        let d := fastTrimSlice hdr i j
        if !d.isEmpty then out := out.push d
        i := j
      else
        i := i + 1
  return out

/-- Single-pass byte-level PTX module scanner extracting raw `(kernelName, bodyLines)` spans
    plus module-level `.shared` and DWARF `.file` tables. Handles multi-line `.entry` headers
    (`k\n()`), multi-line `.reqntid` directives, and multiple `.entry` definitions on the same
    line (`} .visible .entry next() { ... }`). -/
def scanPtxRawEntries (ptx : String) :
    Array (String × Array String × Std.HashMap String String) × Std.HashMap String PtxSmemDecl × Std.HashMap Nat String := Id.run do
  let clean := stripPtxComments ptx
  let n := clean.utf8ByteSize
  let mut globalSmem : Std.HashMap String PtxSmemDecl := {}
  let mut fileTable : Std.HashMap Nat String := {}
  let mut out : Array (String × Array String × Std.HashMap String String) := #[]
  let mut pos : Nat := 0
  let mut topDepth : Int := 0
  let mut inStr : Bool := false
  let mut lastDeclStart : Nat := 0
  while pos < n do
    let b := fastByteAt clean pos
    if inStr then
      if b == 92 && pos + 1 < n then pos := pos + 2
      else
        if b == 34 then inStr := false
        pos := pos + 1
      continue
    if b == 34 then
      inStr := true; pos := pos + 1; continue
    if b == 123 then
      topDepth := topDepth + 1; pos := pos + 1; continue
    if b == 125 then
      if topDepth > 0 then topDepth := topDepth - 1
      pos := pos + 1; lastDeclStart := pos; continue
    if b == 59 then
      pos := pos + 1; lastDeclStart := pos; continue
    if topDepth == 0 && b == 46 then
      let kwStart := pos
      let mut kwEnd := pos + 1
      while kwEnd < n && isPtxIdentByte (fastByteAt clean kwEnd) do
        kwEnd := kwEnd + 1
      let kw := fastSlice clean kwStart kwEnd
      if kw == ".file" then
        let mut e := kwEnd
        let mut sIn := false
        while e < n do
          let eb := fastByteAt clean e
          if sIn then
            if eb == 92 && e + 1 < n then e := e + 2
            else
              if eb == 34 then sIn := false
              e := e + 1
          else if eb == 34 then sIn := true; e := e + 1
          else if eb == 10 || eb == 59 then break
          else e := e + 1
        if let some (fid, fpath) := parsePtxFileDirective? (fastSlice clean kwStart e) then
          fileTable := fileTable.insert fid fpath
        pos := if e < n then e + 1 else e
        lastDeclStart := pos
        continue
      if kw == ".shared" then
        let mut e := kwEnd
        let mut sIn := false
        while e < n do
          let eb := fastByteAt clean e
          if sIn then
            if eb == 92 && e + 1 < n then e := e + 2
            else
              if eb == 34 then sIn := false
              e := e + 1
          else if eb == 34 then sIn := true; e := e + 1
          else if eb == 59 then break
          else e := e + 1
        let declTxt := fastTrimSlice clean lastDeclStart e
        if isSmemDeclLine declTxt then
          if let some d := parseSmemDecl? declTxt then
            globalSmem := globalSmem.insert d.name d
        else if let some d := parseSmemDecl? (fastTrimSlice clean kwStart e) then
          globalSmem := globalSmem.insert d.name d
        pos := if e < n then e + 1 else e
        lastDeclStart := pos
        continue
      if kw == ".entry" then
        -- Skip whitespace after `.entry` and read kernel name identifier
        let mut p := kwEnd
        while p < n && isAsciiWs (fastByteAt clean p) do p := p + 1
        let nmStart := p
        while p < n && isPtxIdentByte (fastByteAt clean p) do p := p + 1
        let kname := fastSlice clean nmStart p
        if !kname.isEmpty then
          -- Scan full header across arbitrary newlines up to `{` (body) or `;` (forward decl)
          let hdrStart := p
          let mut sIn := false
          let mut foundOpen := false
          let mut foundSemi := false
          while p < n do
            let pb := fastByteAt clean p
            if sIn then
              if pb == 92 && p + 1 < n then p := p + 2
              else
                if pb == 34 then sIn := false
                p := p + 1
            else if pb == 34 then sIn := true; p := p + 1
            else if pb == 123 then foundOpen := true; break
            else if pb == 59 then foundSemi := true; break
            else p := p + 1
          if foundOpen then
            let hdrSlice := fastSlice clean hdrStart p
            let paramSpaces := parseHeaderParamSpaces hdrSlice
            let mut body := extractHeaderNtidDirectives hdrSlice
            let bodyStart := p + 1
            p := bodyStart
            let mut depth : Int := 1
            let mut bIn := false
            while p < n && depth > 0 do
              let pb := fastByteAt clean p
              if bIn then
                if pb == 92 && p + 1 < n then p := p + 2
                else
                  if pb == 34 then bIn := false
                  p := p + 1
              else if pb == 34 then bIn := true; p := p + 1
              else if pb == 123 then depth := depth + 1; p := p + 1
              else if pb == 125 then
                depth := depth - 1
                if depth == 0 then break
                p := p + 1
              else p := p + 1
            let bodySlice := fastSlice clean bodyStart p
            for ln in fastSplitLines bodySlice do
              body := body.push ln
            out := out.push (kname, body, paramSpaces)
            pos := if p < n then p + 1 else p
            lastDeclStart := pos
            continue
          else if foundSemi then
            pos := p + 1
            lastDeclStart := pos
            continue
      pos := kwEnd
      continue
    pos := pos + 1
  return (out, globalSmem, fileTable)

/-- Split a PTX module into parsed `.entry` kernels. -/
def parsePtxModuleEntries (ptx : String) : Array ParsedPtxKernel :=
  let (rawEntries, globalSmem, fileTable) := scanPtxRawEntries ptx
  rawEntries.map fun (kname, body, paramSpaces) => parsePtxKernelBody kname body globalSmem fileTable paramSpaces


end TileCert.Isa
