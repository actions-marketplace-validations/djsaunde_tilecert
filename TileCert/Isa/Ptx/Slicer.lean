/-
  TileCert/Isa/Ptx/Slicer.lean — CFG-aware symbolic address slicer, generic address-space
  resolver, and active-lane predicate mask analyzer.
-/
import TileCert.Isa.Ptx.Decoder

namespace TileCert.Isa

open TileCert.Hardware

def findStrIdx (xs : Array String) (x : String) : Option Nat := Id.run do
  for i in [0:xs.size] do
    if xs[i]! == x then return some i
  return none

def parsePtxRegTuple? (tok : String) : Option (Array String) :=
  let s := trimS tok
  if s.startsWith "{" && s.endsWith "}" then
    let inner := ((s.drop 1).dropEnd 1).toString
    let elems := (inner.splitOn ",").toArray.map trimS |>.filter (fun e => !e.isEmpty)
    if elems.isEmpty then none else some elems
  else none

/-- Parse `ld.param` opcode into `(vecLen, elemBytes, typeTag)` for exact offset & width disambiguation.
    Returns `none` for unrecognized/unsupported qualifiers so callers fail closed. -/
def parsePtxParamLoadInfo? (dop : String) : Option (Nat × Nat × String) :=
  let parts := dop.splitOn "."
  let vecLen? : Option Nat :=
    if parts.contains "v2" then some 2
    else if parts.contains "v4" then some 4
    else if parts.any (fun p => p.startsWith "v" && p.length ≥ 2 && (p.drop 1).all Char.isDigit) then none
    else some 1
  match vecLen?, parts.getLast? with
  | some vLen, some ty =>
      let info? : Option (Nat × String) :=
        match ty with
        | "u8" | "b8" => some (1, "u8")
        | "s8" => some (1, "s8")
        | "u16" | "b16" => some (2, "u16")
        | "s16" => some (2, "s16")
        | "u32" | "b32" | "s32" => some (4, "u32")
        | "u64" | "b64" | "s64" => some (8, "u64")
        | "f16" | "bf16" => some (2, ty)
        | "f16x2" | "bf16x2" | "f32" => some (4, ty)
        | "f64" => some (8, ty)
        | "b128" => some (16, ty)
        | _ => none
      info?.map fun (eb, tag) => (vLen, eb, tag)
  | _, _ => none

/-- Narrow a constant `--assume` value according to the `ld.param` element type. -/
def narrowParamConst (tyTag : String) (val : Nat) : Nat :=
  match tyTag with
  | "u8" => val &&& 0xFF
  | "s8" =>
      let b := val &&& 0xFF
      if b ≥ 128 then (0x100000000 - (256 - b)) % 0x100000000 else b
  | "u16" => val &&& 0xFFFF
  | "s16" =>
      let h := val &&& 0xFFFF
      if h ≥ 32768 then (0x100000000 - (65536 - h)) % 0x100000000 else h
  | _ => val % 0x100000000

/-- Collect all distinct non-register base parameter symbols referenced by `ld.param` in `k`. -/
def kernelParamBaseNames (k : ParsedPtxKernel) : Array String := Id.run do
  let mut out : Array String := #[]
  for ins in k.insts do
    if !ins.isLabel && ins.opcode.startsWith "ld.param" && ins.srcs.size > 0 then
      let (pname, _) := parseAddrBracket ins.srcs[0]!
      if !pname.isEmpty && !pname.startsWith "%" && !out.contains pname then
        out := out.push pname
  return out

/-- Exact parameter matching for `--assume` / `--align-arg`:
    1. Exact match on `fullPname` (`pname` when `effOff == 0`, or `pname+effOff` when `effOff > 0`).
    2. When `effOff == 0` and `nm` does not shadow an exact parameter name in `allParams`,
       allow a unique mangled suffix match (`pname.endsWith ("_" ++ nm)`).
    Never performs arbitrary substring matching (`ab` cannot match `abc`) and never
    matches a nonzero byte offset `pname+4` against bare `pname`. -/
def matchPtxParamArg (allParams : Array String) (fullPname pname : String) (effOff : Int) (nm : String) : Bool :=
  if nm == fullPname then true
  else if effOff == 0 && !nm.isEmpty && !allParams.contains nm && pname.endsWith ("_" ++ nm) then
    let suffixHits := allParams.foldl (fun acc p => if p.endsWith ("_" ++ nm) then acc + 1 else acc) 0
    suffixHits ≤ 1
  else false

/-- Resolve a `ld.param` instruction for `targetReg?` into `(pname, effOff, fullPname, tyTag)`.
    Returns `none` for indirect pointer loads, unrecognized qualifiers, or vector tuple mismatches. -/
def resolvePtxParamLoad? (d : RawPtxInst) (targetReg? : Option String) :
    Option (String × Int × String × String) :=
  if d.srcs.size == 0 then none
  else
    let (pname, poff) := parseAddrBracket d.srcs[0]!
    if pname.isEmpty || pname.startsWith "%" then none
    else
      match parsePtxParamLoadInfo? d.opcode with
      | none => none
      | some (vecLen, elemBytes, tyTag) =>
          let dstTuple? := d.dst.bind parsePtxRegTuple?
          let effOff? : Option Int :=
            if vecLen > 1 || dstTuple?.isSome then
              match dstTuple?, targetReg? with
              | some dstElems, some targetReg =>
                  if dstElems.size == vecLen then
                    (findStrIdx dstElems targetReg).map (fun idx => poff + Int.ofNat (idx * elemBytes))
                  else none
              | _, _ => none
            else some poff
          effOff?.map fun effOff =>
            let fullPname :=
              if effOff == 0 then pname
              else if effOff > 0 then s!"{pname}+{effOff}"
              else s!"{pname}{effOff}"
            (pname, effOff, fullPname, tyTag)

def ptxSpecialAliases (tok : String) : List String :=
  match tok with
  | "%ntid.x"   => ["%ntid.x", "ntid.x", "blockDim.x"]
  | "%ntid.y"   => ["%ntid.y", "ntid.y", "blockDim.y"]
  | "%ntid.z"   => ["%ntid.z", "ntid.z", "blockDim.z"]
  | "%nctaid.x" => ["%nctaid.x", "nctaid.x", "gridDim.x"]
  | "%nctaid.y" => ["%nctaid.y", "nctaid.y", "gridDim.y"]
  | "%nctaid.z" => ["%nctaid.z", "nctaid.z", "gridDim.z"]
  | "%ctaid.x"  => ["%ctaid.x", "ctaid.x", "blockIdx.x"]
  | "%ctaid.y"  => ["%ctaid.y", "ctaid.y", "blockIdx.y"]
  | "%ctaid.z"  => ["%ctaid.z", "ctaid.z", "blockIdx.z"]
  | "%tid.y"    => ["%tid.y", "tid.y", "threadIdx.y"]
  | "%tid.z"    => ["%tid.z", "tid.z", "threadIdx.z"]
  | "%warpid"   => ["%warpid", "warpid"]
  | _           => []

def lookupConstArg? (constArgs : List (String × Nat)) (tok0 : String) : Option Nat :=
  if constArgs.isEmpty then none
  else
    let tok := trimS tok0
    let aliases := ptxSpecialAliases tok
    let stripped := if tok.startsWith "%" then (tok.drop 1).toString else tok
    match constArgs.find? (fun (nm, _) =>
      nm == tok ||
      (tok.startsWith "%" && nm == stripped) ||
      "%" ++ nm == tok ||
      aliases.contains nm) with
    | some (_, v) => some v
    | none => none

def mapSpecialVar? (k : ParsedPtxKernel) (tok : String) (warpIdx : Nat := 0) : Option SymPtxExpr :=
  let ny := max 1 (k.ntidY?.getD 1)
  let nz := max 1 (k.ntidZ?.getD 1)
  match k.ntidX? with
  | some nx =>
      if nx > 0 && (ny > 1 || nz > 1) then
        if nx % 32 == 0 then
          let wPerRow := nx / 32
          let wx := warpIdx % wPerRow
          let wy := (warpIdx / wPerRow) % ny
          let wz := warpIdx / (wPerRow * ny)
          match tok with
          | "%tid.x" => some (if wx == 0 then .var "l" else .bin .add (.var "l") (.const (wx * 32)))
          | "%laneid" => some (.var "l")
          | "%tid.y" => some (.const wy)
          | "%tid.z" => some (.const wz)
          | _ => none
        else
          let tExpr : SymPtxExpr :=
            if warpIdx == 0 then .var "l" else .bin .add (.var "l") (.const (warpIdx * 32))
          match tok with
          | "%tid.x" => some (.bin .rem tExpr (.const nx))
          | "%laneid" => some (.var "l")
          | "%tid.y" => some (.bin .rem (.bin .div tExpr (.const nx)) (.const ny))
          | "%tid.z" => some (.bin .div tExpr (.const (nx * ny)))
          | _ => none
      else
        match tok with
        | "%tid.x" => some (if warpIdx == 0 then .var "l" else .bin .add (.var "l") (.const (warpIdx * 32)))
        | "%laneid" => some (.var "l")
        | "%tid.y" | "%tid.z" => some (.const 0)
        | _ => none
  | none =>
      match tok with
      | "%tid.x" => some (if warpIdx == 0 then .var "l" else .bin .add (.var "l") (.const (warpIdx * 32)))
      | "%laneid" => some (.var "l")
      | _ => none

/-- Binary search for the last element in sorted `arr` strictly less than `bound`. -/
def lastLtSorted? (arr : Array Nat) (bound : Nat) : Option Nat := Id.run do
  if arr.isEmpty || arr[0]! ≥ bound then return none
  let mut lo : Nat := 0
  let mut hi : Nat := arr.size
  while lo + 1 < hi do
    let mid := (lo + hi) / 2
    if arr[mid]! < bound then lo := mid else hi := mid
  return some arr[lo]!

/-- Collect all definitions of `tok` reaching `beforePc` in `k`/`cfg`, preserving earlier
    definitions across predicated writes (`@%p mov/ld/...`) AND traversing all CFG predecessors
    including loop back-edges and self-loops (`pp ≥ pbb`, full `[startPc, endPc)` block scan)
    so loop-carried updates appearing after `beforePc` are never missed. -/
def reachingDefs (k : ParsedPtxKernel) (allDefs : Std.HashMap String (Array Nat)) (cfg : PtxCfg)
    (tok : String) (beforePc : Nat) : Array Nat := Id.run do
  let some candsAll := allDefs[tok]? | return #[]
  if candsAll.isEmpty then return #[]
  let isPredAt (pc : Nat) : Bool :=
    pc < k.insts.size && k.insts[pc]!.pred.isSome
  let collectInBlock (startPc hiPc : Nat) : Array Nat × Bool := Id.run do
    let mut acc : Array Nat := #[]
    let mut curHi := hiPc
    let mut killed := false
    while true do
      match lastLtSorted? candsAll curHi with
      | none => break
      | some pcLast =>
          if pcLast < startPc then break
          acc := acc.push pcLast
          if !isPredAt pcLast then
            killed := true
            break
          curHi := pcLast
    return (acc, killed)
  if candsAll.size == 1 && candsAll[0]! < beforePc && !isPredAt candsAll[0]! then
    return #[candsAll[0]!]
  let useBb := if beforePc < cfg.pcToBb.size then cfg.pcToBb[beforePc]! else 0
  let mut found : Array Nat := #[]
  if useBb < cfg.blocks.size then
    let curBb := cfg.blocks[useBb]!
    let (localDefs, killed) := collectInBlock curBb.startPc beforePc
    for d in localDefs do
      if !found.contains d then found := found.push d
    if killed then return found.qsort (· < ·)
  -- Full cyclic CFG predecessor DFS (including back-edges and self-loops on `useBb`)
  -- using O(log D) per-block PC range lookup over the full `[pBb.startPc, pBb.endPc)`.
  let mut visited : Std.HashSet Nat := {}
  let mut stack : Array Nat := if useBb < cfg.blocks.size then cfg.blocks[useBb]!.preds else #[]
  while !stack.isEmpty do
    let pbb := stack[stack.size - 1]!
    stack := stack.pop
    if visited.contains pbb then continue
    visited := visited.insert pbb
    if pbb < cfg.blocks.size then
      let pBb := cfg.blocks[pbb]!
      let (blkDefs, killed) := collectInBlock pBb.startPc pBb.endPc
      for d in blkDefs do
        if !found.contains d then found := found.push d
      if !killed then
        for pp in pBb.preds do
          if !visited.contains pp then stack := stack.push pp
  if found.isEmpty then
    match lastLtSorted? candsAll beforePc with
    | some lastBefore => return #[lastBefore]
    | none => return #[]
  return found.qsort (· < ·)

def symExprSizeBounded (cap : Nat) : SymPtxExpr → Nat
  | .const _ | .var _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => 1
  | .unOp _ a | .shfl _ a _ _ =>
      if cap ≤ 1 then cap else min cap (1 + symExprSizeBounded (cap - 1) a)
  | .bin _ a b =>
      if cap ≤ 1 then cap
      else
        let sa := symExprSizeBounded (cap - 1) a
        if 1 + sa ≥ cap then cap
        else min cap (1 + sa + symExprSizeBounded (cap - 1 - sa) b)
  | .lop3 a b c _ | .bfe a b c | .prmt a b c =>
      if cap ≤ 1 then cap
      else
        let sa := symExprSizeBounded (cap - 1) a
        if 1 + sa ≥ cap then cap
        else
          let sb := symExprSizeBounded (cap - 1 - sa) b
          if 1 + sa + sb ≥ cap then cap
          else min cap (1 + sa + sb + symExprSizeBounded (cap - 1 - sa - sb) c)
  | .bfi f a p l =>
      if cap ≤ 1 then cap
      else
        let sf := symExprSizeBounded (cap - 1) f
        if 1 + sf ≥ cap then cap
        else
          let sa := symExprSizeBounded (cap - 1 - sf) a
          if 1 + sf + sa ≥ cap then cap
          else
            let sp := symExprSizeBounded (cap - 1 - sf - sa) p
            if 1 + sf + sa + sp ≥ cap then cap
            else min cap (1 + sf + sa + sp + symExprSizeBounded (cap - 1 - sf - sa - sp) l)

def simplifyRingMod (op : PtxBinOp) (l r : SymPtxExpr) : SymPtxExpr :=
  -- Collapse identical-operand DAG diamonds (`add x x -> shl x 1`, `xor x x -> 0`, etc.)
  -- and bound total AST tree size so downstream evaluation stays linear-time on mega-kernels.
  if l == r then
    match op with
    | .add => simplifyBin .shl l (.const 1)
    | .sub | .bxor => .const 0
    | .band | .bor => l
    | _ =>
        if symExprSizeBounded 512 l * 2 ≥ 512 then .var "opaque_dag"
        else simplifyBin op l r
  else
    let sl := symExprSizeBounded 512 l
    let sr := symExprSizeBounded 512 r
    if sl + sr ≥ 512 then .var "opaque_dag"
    else
      match op, l, r with
      | .rem, x, .const m =>
          if (!x.hasL) && (!x.onlyLK) && (!x.usesParam) && (m == 2 || m == 3 || m == 4 || m == 8) then .stage m
          else simplifyBin op l r
      | .band, x, .const m =>
          if (!x.hasL) && (!x.onlyLK) && (!x.usesParam) && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
          else simplifyBin op l r
      | .band, .const m, x =>
          if (!x.hasL) && (!x.onlyLK) && (!x.usesParam) && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
          else simplifyBin op l r
      | _, _, _ => simplifyBin op l r

def combinePaths (op : PtxBinOp) (lhs rhs : Array SymPtxExpr) (maxPaths : Nat) : Array SymPtxExpr := Id.run do
  let mut out : Array SymPtxExpr := #[]
  let mut truncated := false
  for l in lhs do
    for r in rhs do
      if out.size ≥ maxPaths then
        truncated := true
        break
      out := out.push (simplifyRingMod op l r)
    if truncated then break
  if truncated then
    out := out.push (.var "opaque_path_trunc")
  return out

def symHasPhi : SymPtxExpr → Bool
  | .var nm => nm.startsWith "phi_" || nm == "opaque_budget" || nm == "opaque_path_trunc"
  | .const _ | .k2 | .stage _ | .iv _ | .argAligned _ _ => false
  | .bin _ a b => symHasPhi a || symHasPhi b
  | .unOp _ a => symHasPhi a
  | .bfe a p l => symHasPhi a || symHasPhi p || symHasPhi l
  | .bfi f a p l => symHasPhi f || symHasPhi a || symHasPhi p || symHasPhi l
  | .lop3 a b c _ => symHasPhi a || symHasPhi b || symHasPhi c
  | .prmt a b s => symHasPhi a || symHasPhi b || symHasPhi s
  | .shfl _ a _ _ => symHasPhi a

/-- Sound static taint scan identifying any `.shared` symbol whose address flows into a
    non-additive operation (e.g., `and`, `or`, `xor`, `shl`, `shr`, `mul`, `mad` multiplier,
    `div`, `rem`, `setp`, `bfe`, `bfi`, `lop3`, `shf`, `prmt`, `shfl`, or stored data).
    For purely additive uses of a `>= 4`-byte-aligned `.shared` symbol (`mov`, `cvta.shared`,
    `add`, `sub base, off`, `mad` accumulator, or `[reg+imm]` address), Theorem 1
    (`nvidiaRelConflictEquiv_add_wordAligned`) guarantees placement invariance across every
    aligned base `B`; non-additive uses must remain symbolic (`argAligned`) rather than
    substituting `B = 0`. -/
def findNonAdditiveSmemSyms (k : ParsedPtxKernel) : Std.HashSet String := Id.run do
  if k.smemDecls.isEmpty then return {}
  let mut taint : Std.HashMap String (List String) := {}
  let mut bad : Std.HashSet String := {}
  let addSyms (cur : List String) (extra : List String) : List String :=
    extra.foldl (fun acc s => if acc.contains s then acc else s :: acc) cur
  let symsOf (tmap : Std.HashMap String (List String)) (rawTok : String) : List String :=
    let t := trimS rawTok
    let inner :=
      if t.startsWith "[" && t.endsWith "]" then (parseAddrBracket t).1 else t
    let direct := if k.smemDecls.contains inner then [inner] else []
    addSyms direct (tmap.getD inner [])
  -- Two forward passes handle straight-line code and back-edge loop-carried dependencies.
  for _ in [0:2] do
    for ins in k.insts do
      if ins.isLabel then continue
      let op := ins.opcode
      -- If a predicate derived from a `.shared` symbol guards any non-branch instruction
      -- (e.g., predicated address arithmetic or predicated SMEM), mark its symbols non-additive.
      if let some ptok := ins.pred then
        if !op.startsWith "bra" then
          let pClean := if ptok.startsWith "!" then (ptok.drop 1).toString else ptok
          for sym in symsOf taint pClean do bad := bad.insert sym
      let isShiftZero :=
        (op.startsWith "shr." || op.startsWith "shl.") &&
        ins.srcs.size == 2 && parseIntConst? ins.srcs[1]! == some 0
      let isMovOrCvt :=
        op.startsWith "mov." || op.startsWith "cvta.shared" || op.startsWith "cvta.to.shared" ||
        op == "cvt.u64.u32" || op == "cvt.u32.u64" || op == "cvt.s64.s32" || op == "cvt.u32.u32" ||
        isShiftZero
      let isPredProp :=
        op.startsWith "setp." || op == "and.pred" || op == "or.pred" || op == "xor.pred" || op == "not.pred"
      let isAdd := op.startsWith "add."
      let isSub := op.startsWith "sub."
      let isMad := op.startsWith "mad." || op.startsWith "fma."
      let isMem :=
        op.startsWith "ld." || op.startsWith "st." || op.startsWith "atom." ||
        op.startsWith "red." || op.startsWith "cp.async"
      let mut dstSyms : List String := []
      if isMovOrCvt then
        if ins.srcs.size ≥ 1 then
          dstSyms := addSyms dstSyms (symsOf taint ins.srcs[0]!)
      else if isPredProp then
        -- Propagate taint into predicate register; safe if only consumed by `bra` (CFG explores both targets),
        -- but flagged above if consumed by predicated non-branch instructions or below by `selp`.
        for s in ins.srcs do
          dstSyms := addSyms dstSyms (symsOf taint s)
      else if isAdd then
        let mut hitCnt : Nat := 0
        for s in ins.srcs do
          let ss := symsOf taint s
          if !ss.isEmpty then hitCnt := hitCnt + 1
          dstSyms := addSyms dstSyms ss
        if hitCnt ≥ 2 then
          for sym in dstSyms do bad := bad.insert sym
      else if isSub then
        if ins.srcs.size ≥ 1 then
          dstSyms := addSyms dstSyms (symsOf taint ins.srcs[0]!)
        for i in [1:ins.srcs.size] do
          for s in symsOf taint ins.srcs[i]! do
            bad := bad.insert s
      else if isMad then
        if ins.srcs.size ≥ 3 then
          for s in symsOf taint ins.srcs[0]! do bad := bad.insert s
          for s in symsOf taint ins.srcs[1]! do bad := bad.insert s
          dstSyms := addSyms dstSyms (symsOf taint ins.srcs[2]!)
        else
          for s in ins.srcs do
            for sym in symsOf taint s do bad := bad.insert sym
      else if isMem then
        -- Only the `[addr]` bracket operand is a translation-invariant address consumer;
        -- any tainted non-bracket operand (e.g., storing a pointer value) is non-additive.
        for s in ins.srcs do
          let ts := trimS s
          if !(ts.startsWith "[" && ts.endsWith "]") then
            for sym in symsOf taint ts do bad := bad.insert sym
      else if op.startsWith "bra" then
        pure ()
      else
        -- Any bitwise, shift, multiply, selp, shuffle, or unrecognized op marks tainted syms non-additive.
        for s in ins.srcs do
          for sym in symsOf taint s do bad := bad.insert sym
      if !dstSyms.isEmpty then
        if let some d0 := ins.dst then
          let cleaned := d0.replace "{" " " |>.replace "}" " " |>.replace "," " " |>.replace "|" " "
          for r in cleaned.splitOn " " do
            let rt := trimS r
            if !rt.isEmpty then
              taint := taint.insert rt (addSyms (taint.getD rt []) dstSyms)
  return bad

structure PtxSliceState where
  memo          : Std.HashMap (String × Nat) (Array SymPtxExpr) := {}
  defMemo       : Std.HashMap Nat (Array SymPtxExpr) := {}
  budget        : Nat := 2048
  nonAddSmem?   : Option (Std.HashSet String) := none

partial def slicePtxToken (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (alignedArgs : List (String × Nat))
    (constArgs : List (String × Nat))
    (siteLoopOrder : Array Nat)
    (tok0 : String) (atPc depth maxPaths : Nat) (active : List (String × Nat))
    (warpIdx : Nat := 0)
    (siteActiveMask : Nat := fullWarpMask32)
    (evalPred? : String → Nat → Option Nat := fun _ _ => none) :
    StateM PtxSliceState (Array SymPtxExpr) := do
  if depth > 96 then return #[.var "opaque_depth"]
  let tok := trimS tok0
  match lookupConstArg? constArgs tok with
  | some v => return #[.const (v % 0x100000000)]
  | none => pure ()
  match mapSpecialVar? k tok warpIdx with
  | some e => return #[e]
  | none => pure ()
  match k.smemDecls[tok]? with
  | some d =>
      if d.isExtern then return #[.argAligned d.name (max d.alignBytes 128)]
      else
        let stCur ← get
        let nonAdd := match stCur.nonAddSmem? with
          | some s => s
          | none =>
              let s := findNonAdditiveSmemSyms k
              s
        if stCur.nonAddSmem?.isNone then
          set { stCur with nonAddSmem? := some nonAdd }
        if d.alignBytes < 4 || nonAdd.contains d.name then
          return #[.argAligned d.name (max 1 d.alignBytes)]
        else
          return #[.const d.baseOffset]
  | none => pure ()
  if tok.startsWith "[" && tok.endsWith "]" then
    let (r2, o2) := parseAddrBracket tok
    let bp ← slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder r2 atPc (depth + 1) maxPaths active warpIdx siteActiveMask evalPred?
    if o2 == 0 then return bp
    else
      let op := if o2 > 0 then PtxBinOp.add else PtxBinOp.sub
      return combinePaths op bp #[.const o2.natAbs] maxPaths
  match parseIntConst? tok with
  | some v =>
      let u := (v % (0x100000000 : Int)).toNat
      return #[.const u]
  | none => pure ()
  let st0 ← get
  if st0.budget == 0 then return #[.var "opaque_budget"]
  let tokActive := active.any (fun p => p.1 == tok)
  if !tokActive then
    if let some cached := st0.memo[(tok, atPc)]? then
      return if cached.size > maxPaths then
        (cached.extract 0 maxPaths).push (.var "opaque_path_trunc")
      else cached
  set { st0 with budget := st0.budget - 1 }
  -- Check affine loop IV before chasing cyclic edges (inner loop -> `k`, outer loop -> `k2`)
  match loopIvs[tok]? with
  | some info =>
      if !tokActive && info.hdrStart ≤ atPc && atPc < info.maxEnd then
        let initPaths ← slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
          k.insts[info.initPc]! info.initPc depth maxPaths ((tok, info.initPc) :: active) warpIdx siteActiveMask evalPred?
        let ivExpr : SymPtxExpr :=
          match findArrayIdx siteLoopOrder info.hdrBb with
          | some idx => if idx == 0 then .var "k" else if idx == 1 then .k2 else .iv idx
          | none => .var "k"
        let stepTerm := simplifyBin .mul ivExpr (.const info.stride.natAbs)
        let op := if info.stride ≥ 0 then PtxBinOp.add else PtxBinOp.sub
        let res := initPaths.map fun ip => simplifyBin op ip stepTerm
        if res.all (fun e => !symHasPhi e) then
          modify fun s => { s with memo := s.memo.insert (tok, atPc) res }
        return res
  | none => pure ()
  let rdefs := reachingDefs k allDefs cfg tok atPc
  if rdefs.isEmpty then
    match lookupConstArg? constArgs tok with
    | some v => return #[.const (v % 0x100000000)]
    | none =>
      match alignedArgs.find? (fun (nm, _) => nm == tok || (tok.startsWith "%" && nm == (tok.drop 1).toString)) with
      | some (_, al) => return #[.argAligned tok al]
      | none => return #[.var ("p_" ++ tok)]
  else if rdefs.any (fun dPc => active.contains (tok, dPc)) then
    return #[.var ("phi_" ++ tok)]
  else
    let mut res : Array SymPtxExpr := #[]
    let mut truncated := false
    for dPc in rdefs do
      let d := k.insts[dPc]!
      let canUseDefMemo :=
        rdefs.size == 1 &&
        siteActiveMask == fullWarpMask32 &&
        !(match d.dst with | some ds => fastByteAt (trimS ds) 0 == 123 | none => false)
      let stCur ← get
      let sub ←
        if canUseDefMemo then
          match stCur.defMemo[dPc]? with
          | some cached =>
              pure (if cached.size > maxPaths then
                (cached.extract 0 maxPaths).push (.var "opaque_path_trunc")
              else cached)
          | none => do
              let s ← slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
                d dPc depth maxPaths ((tok, dPc) :: active) warpIdx siteActiveMask evalPred?
              let stAfter ← get
              if stAfter.budget > 0 && s.all (fun e => !symHasPhi e) then
                modify fun st => { st with defMemo := st.defMemo.insert dPc s }
              pure s
        else
          slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
            d dPc depth maxPaths ((tok, dPc) :: active) warpIdx siteActiveMask evalPred?
      for e in sub do
        if res.size ≥ maxPaths then
          truncated := true
          break
        res := res.push e
      if truncated then break
    if truncated then
      res := res.push (.var "opaque_path_trunc")
    -- Under a potentially divergent conditional branch, multiple reaching definitions that yield
    -- distinct lane expressions can execute on different lanes of the SAME reconverged warp.
    -- Evaluating each path in isolation would miss cross-branch bank conflicts, so widen to opaque.
    if rdefs.size > 1 then
      let hasCondBr := k.insts.any fun ins =>
        !ins.isLabel && ins.pred.isSome &&
        ((ins.opcode.startsWith "bra" && !ins.opcode.startsWith "bra.uni") ||
         ins.opcode == "exit" || ins.opcode == "ret")
      if hasCondBr then
        let mut uniq : Array SymPtxExpr := #[]
        for e in res do
          if !uniq.contains e then uniq := uniq.push e
        if uniq.size > 1 then
          res := #[.var ("div_join_" ++ tok)]
    let stEnd ← get
    if stEnd.budget > 0 && !tokActive && res.all (fun e => !symHasPhi e) then
      modify fun s => { s with memo := s.memo.insert (tok, atPc) res }
    return res
where
  slicePtxDef (k : ParsedPtxKernel) (cfg : PtxCfg)
      (allDefs : Std.HashMap String (Array Nat))
      (loopIvs : Std.HashMap String PtxLoopIvInfo)
      (alignedArgs : List (String × Nat))
      (constArgs : List (String × Nat))
      (siteLoopOrder : Array Nat)
      (d : RawPtxInst) (dPc depth maxPaths : Nat) (active : List (String × Nat))
      (warpIdx : Nat := 0)
      (siteActiveMask : Nat := fullWarpMask32)
      (evalPred? : String → Nat → Option Nat := fun _ _ => none) :
      StateM PtxSliceState (Array SymPtxExpr) := do
    let recSlice (tok : String) (mp : Nat := maxPaths) :=
      slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder tok dPc (depth + 1) mp active warpIdx siteActiveMask evalPred?
    let dop := d.opcode
    let bop := fastBeforeDot dop
    if d.pred.isSome then
      return #[.var ("opaque_pred_" ++ bop)]
    let applyUn (uOp : PtxUnOp) (es : Array SymPtxExpr) : Array SymPtxExpr :=
      es.map fun ae =>
        match uOp, ae with
        | _, .const v => .const (evalPtxUnOp uOp (UInt32.ofNat v)).toNat
        | .zext16, .unOp .zext16 x => .unOp .zext16 x
        | .zext16, .unOp .zext8 x => .unOp .zext8 x
        | .zext8, .unOp .zext8 x => .unOp .zext8 x
        | _, _ => .unOp uOp ae
    if dop.startsWith "ld.param" then
      let targetReg? := active.head?.map Prod.fst
      match resolvePtxParamLoad? d targetReg? with
      | none =>
          let (pname, _) := if d.srcs.size > 0 then parseAddrBracket d.srcs[0]! else ("param", 0)
          return #[.var s!"opaque_ld_param_{dPc}_{pname}"]
      | some (pname, effOff, fullPname, tyTag) =>
          let allParams := kernelParamBaseNames k
          match constArgs.find? (fun (nm, _) => matchPtxParamArg allParams fullPname pname effOff nm) with
          | some (_, val) => return #[.const (narrowParamConst tyTag val)]
          | none =>
            match alignedArgs.find? (fun (nm, _) => matchPtxParamArg allParams fullPname pname effOff nm) with
            | some (_, al) =>
                let alignSym := if tyTag == "u32" || tyTag == "u64" then fullPname else s!"{fullPname}:{tyTag}"
                return #[.argAligned alignSym al]
            | none =>
                let varSym := if tyTag == "u32" then fullPname else s!"{fullPname}:{tyTag}"
                return #[.var ("param_" ++ varSym)]
    else if let some movW := decodePtxMov? dop d.srcs then
      -- Handle vector unpack `mov.b32 {%rs1, %rs2}, %r0` / `mov.b64 {%r1, %r2}, %rd0`
      match d.dst.bind parsePtxRegTuple?, active.head? with
      | some dstElems, some (targetReg, _) =>
          let srcPaths ← recSlice d.srcs[0]!
          match findStrIdx dstElems targetReg with
          | some 0 =>
              return if movW == 32 && dstElems.size == 2 then applyUn .zext16 srcPaths
              else if movW == 64 && dstElems.size == 2 then srcPaths
              else #[.var "opaque_mov_vec"]
          | some 1 =>
              return if movW == 32 && dstElems.size == 2 then
                combinePaths .shr srcPaths #[.const 16] maxPaths
              else #[.var "opaque_mov_hi"]
          | _ => return #[.var "opaque_mov_vec"]
      | _, _ =>
          -- Handle vector pack `mov.b32 %r0, {%rs1, %rs2}` / `mov.b64 %rd0, {%r1, %r2}`
          match parsePtxRegTuple? d.srcs[0]! with
          | some srcElems =>
              if srcElems.size == 2 && movW == 32 then
                let lo := applyUn .zext16 (← recSlice srcElems[0]!)
                let hi := applyUn .zext16 (← recSlice srcElems[1]!)
                return combinePaths .bor lo (combinePaths .shl hi #[.const 16] maxPaths) maxPaths
              else if srcElems.size == 2 && movW == 64 then
                recSlice srcElems[0]!
              else return #[.var "opaque_mov_pack"]
          | none =>
              let sp ← recSlice d.srcs[0]!
              return if movW == 16 then applyUn .zext16 sp else sp
    else if let some cvtInfo := decodePtxCvt? dop d.srcs then
      let srcPaths ← recSlice d.srcs[0]!
      let extPaths :=
        match cvtInfo.extOp? with
        | some uOp => applyUn uOp srcPaths
        | none => srcPaths
      if cvtInfo.dstWidth == 16 then
        return applyUn (if cvtInfo.dstSigned then .sext16 else .zext16) extPaths
      else if cvtInfo.dstWidth == 8 then
        return applyUn (if cvtInfo.dstSigned then .sext8 else .zext8) extPaths
      else return extPaths
    else if decodePtxCvtaShared? dop d.srcs then
      recSlice d.srcs[0]!
    else if let some (isRight, isWrap) := decodePtxShfB32? dop d.srcs then
      let shVals? : Option (Array Nat) ←
        match parseIntConst? d.srcs[2]! with
        | some iv => pure (some #[((iv % (0x100000000 : Int)).toNat)])
        | none => do
            let sp ← recSlice d.srcs[2]!
            if sp.isEmpty then pure none
            else
              let mut vs : Array Nat := #[]
              let mut allConst := true
              for e in sp do
                match e with
                | SymPtxExpr.const v =>
                    if !vs.contains v then vs := vs.push v
                | _ => allConst := false
              pure (if allConst then some vs else none)
      match shVals? with
      | some svs =>
          let a ← recSlice d.srcs[0]!
          let b ← recSlice d.srcs[1]!
          let mut out : Array SymPtxExpr := #[]
          let mut truncated := false
          for sv in svs do
            let s := if isWrap then sv % 32 else min sv 32
            let sub :=
              if isRight then
                if s == 0 then a
                else if s ≥ 32 then b
                else combinePaths .bor (combinePaths .shr a #[.const s] maxPaths) (combinePaths .shl b #[.const (32 - s)] maxPaths) maxPaths
              else
                if s == 0 then b
                else if s ≥ 32 then a
                else combinePaths .bor (combinePaths .shl b #[.const s] maxPaths) (combinePaths .shr a #[.const (32 - s)] maxPaths) maxPaths
            for e in sub do
              if out.size ≥ maxPaths then
                truncated := true
                break
              out := out.push e
            if truncated then break
          if truncated then out := out.push (.var "opaque_path_trunc")
          return out
      | none => return #[.var "opaque_shf"]
    else if let some selpW := decodePtxSelp? dop d.srcs then
      let tp0 ← recSlice d.srcs[0]!
      let fp0 ← recSlice d.srcs[1]!
      let tp := if selpW == 16 then applyUn .zext16 tp0 else tp0
      let fp := if selpW == 16 then applyUn .zext16 fp0 else fp0
      if tp == fp then return tp
      else
        match evalPred? d.srcs[2]! dPc with
        | some pm =>
            if (siteActiveMask &&& pm) == siteActiveMask then return tp
            else if (siteActiveMask &&& pm) == 0 then return fp
            else return #[.var "opaque_selp"]
        | none => return #[.var "opaque_selp"]
    else if let some binInfo := decodePtxBinOp? dop d.srcs then
      let lhs0 ← recSlice d.srcs[0]!
      let rhs0 ← recSlice d.srcs[1]!
      let isDivOrRem := binInfo.op == .div || binInfo.op == .rem || binInfo.op == .sdiv || binInfo.op == .srem
      if isDivOrRem && rhs0.any (fun e => match e with | .const c => c == 0 | _ => true) then
        return #[.var "opaque_div0"]
      if binInfo.is16BitDst then
        let (lhs, rhs) :=
          if binInfo.is16BitSignedIn then
            (applyUn .sext16 lhs0, applyUn .sext16 rhs0)
          else if binInfo.is16BitUnsignedIn then
            (applyUn .zext16 lhs0, applyUn .zext16 rhs0)
          else
            (lhs0, rhs0)
        return applyUn .zext16 (combinePaths binInfo.op lhs rhs maxPaths)
      else
        return combinePaths binInfo.op lhs0 rhs0 maxPaths
    else if (dop == "shr.u64" || dop == "shr.s64" || dop == "shr.b64" || dop == "shl.b64") && d.srcs.size ≥ 2 then
      -- Identity 64-bit shift-by-0 preserves the exact pointer expression (all non-zero 64-bit shifts widen to opaque).
      match parseIntConst? d.srcs[1]! with
      | some 0 => recSlice d.srcs[0]!
      | _ => return #[.var ("opaque_" ++ bop)]
    else if let some madInfo := decodePtxMad? dop d.srcs then
      let a ← recSlice d.srcs[0]!
      let b ← recSlice d.srcs[1]!
      let c ← recSlice d.srcs[2]!
      let res := combinePaths .add (combinePaths madInfo.mulOp a b maxPaths) c maxPaths
      return if madInfo.is16BitDst then applyUn .zext16 res else res
    else if let some unInfo := decodePtxUnOp? dop d.srcs then
      let a ← recSlice d.srcs[0]!
      if unInfo.is16BitSextIn then
        return applyUn .zext16 (applyUn unInfo.op (applyUn .sext16 a))
      else if unInfo.is16BitDst then
        return applyUn .zext16 (applyUn unInfo.op a)
      else
        return applyUn unInfo.op a
    else if isExactPtxPrmtB32 dop d.srcs then
      let a ← recSlice d.srcs[0]!
      let b ← recSlice d.srcs[1]!
      let sel ← recSlice d.srcs[2]!
      if a.isEmpty || b.isEmpty || sel.isEmpty then return #[.var "opaque_prmt"]
      let mut out : Array SymPtxExpr := #[]
      let mut truncated := false
      for ae in a do
        for be in b do
          for se in sel do
            if out.size ≥ maxPaths then truncated := true; break
            let e := match ae, be, se with
              | .const va, .const vb, .const vs =>
                  .const (evalPtxPrmt (UInt32.ofNat va) (UInt32.ofNat vb) (UInt32.ofNat vs)).toNat
              | _, _, _ => .prmt ae be se
            out := out.push e
          if truncated then break
        if truncated then break
      if truncated then out := out.push (.var "opaque_path_trunc")
      return out
    else if let some mode := decodePtxShflB32? dop d.srcs then
      let srcPaths ← recSlice d.srcs[0]!
      let offVals? : Option (Array Nat) ←
        match parseIntConst? d.srcs[1]! with
        | some iv => pure (some #[((iv % (0x100000000 : Int)).toNat)])
        | none => do
            let opaths ← recSlice d.srcs[1]!
            if opaths.isEmpty then pure none
            else
              let mut vs : Array Nat := #[]
              let mut allConst := true
              for e in opaths do
                match e with
                | SymPtxExpr.const v => if !vs.contains v then vs := vs.push v
                | _ => allConst := false
              pure (if allConst then some vs else none)
      let clampVals? : Option (Array Nat) ←
        match parseIntConst? d.srcs[2]! with
        | some iv => pure (some #[((iv % (0x100000000 : Int)).toNat)])
        | none => do
            let cpaths ← recSlice d.srcs[2]!
            if cpaths.isEmpty then pure none
            else
              let mut vs : Array Nat := #[]
              let mut allConst := true
              for e in cpaths do
                match e with
                | SymPtxExpr.const v => if !vs.contains v then vs := vs.push v
                | _ => allConst := false
              pure (if allConst then some vs else none)
      match offVals?, clampVals? with
      | some ovs, some cvs =>
          let mut out : Array SymPtxExpr := #[]
          let mut truncated := false
          for se in srcPaths do
            for ov in ovs do
              for cv in cvs do
                if out.size ≥ maxPaths then truncated := true; break
                out := out.push (if !se.hasL then se else .shfl mode se ov cv)
              if truncated then break
            if truncated then break
          if truncated then out := out.push (.var "opaque_path_trunc")
          return out
      | _, _ => return #[.var "opaque_shfl"]
    else if isExactPtxBfeU32 dop d.srcs then
      let a ← recSlice d.srcs[0]!
      let p ← recSlice d.srcs[1]!
      let l ← recSlice d.srcs[2]!
      if a.isEmpty || p.isEmpty || l.isEmpty then return #[.var "opaque_bfe"]
      let mut out : Array SymPtxExpr := #[]
      let mut truncated := false
      for ae in a do
        for pe in p do
          for le in l do
            if out.size ≥ maxPaths then truncated := true; break
            out := out.push (.bfe ae pe le)
          if truncated then break
        if truncated then break
      if truncated then out := out.push (.var "opaque_path_trunc")
      return out
    else if isExactPtxBfiB32 dop d.srcs then
      let f ← recSlice d.srcs[0]!
      let a ← recSlice d.srcs[1]!
      let p ← recSlice d.srcs[2]!
      let l ← recSlice d.srcs[3]!
      if f.isEmpty || a.isEmpty || p.isEmpty || l.isEmpty then return #[.var "opaque_bfi"]
      let mut out : Array SymPtxExpr := #[]
      let mut truncated := false
      for fe in f do
        for ae in a do
          for pe in p do
            for le in l do
              if out.size ≥ maxPaths then truncated := true; break
              out := out.push (.bfi fe ae pe le)
            if truncated then break
          if truncated then break
        if truncated then break
      if truncated then out := out.push (.var "opaque_path_trunc")
      return out
    else if isExactPtxLop3B32 dop d.srcs then
      let a ← recSlice d.srcs[0]!
      let b ← recSlice d.srcs[1]!
      let c ← recSlice d.srcs[2]!
      let imm := parseIntConst? d.srcs[3]!
      match imm with
      | some iv =>
          if a.isEmpty || b.isEmpty || c.isEmpty then return #[.var "opaque_lop3"]
          let mut out : Array SymPtxExpr := #[]
          let mut truncated := false
          for ae in a do
            for be in b do
              for ce in c do
                if out.size ≥ maxPaths then truncated := true; break
                out := out.push (.lop3 ae be ce iv.toNat)
              if truncated then break
            if truncated then break
          if truncated then out := out.push (.var "opaque_path_trunc")
          return out
      | none => return #[.var "opaque_lop3"]
    else return #[.var ("opaque_" ++ bop)]

/-- Trace the backward address slice of `instIdx` to identify a unique static `.shared` symbol
    (for per-symbol SMEM bounds checking) and detect multi-warp thread/CTA coordinate usage.
    Returns `(symDecl?, multiWarp, tidXWarp, usesUnmaskedTidX)`. -/
def findSmemSymAndMultiWarp (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (instIdx : Nat) :
    (Option PtxSmemDecl × Bool × Bool × Bool) := Id.run do
  let ins0 := k.insts[instIdx]!
  if ins0.srcs.isEmpty then return (none, false, false, false)
  let (reg0, _) := parseAddrBracket ins0.srcs[0]!
  -- Worklist entries: `(tokRaw, atPc, underShift, underMask31)`
  let mut work : Array (String × Nat × Bool × Bool) := #[(reg0, instIdx, false, false)]
  let mut visitedStates : Std.HashSet (Nat × Bool × Bool) := {}
  let mut foundSym? : Option PtxSmemDecl := none
  let mut sawExtern := false
  let mut ambiguous := false
  let mut multiWarp := false
  let mut tidXWarp := false
  let mut unmaskedTidX := false
  let mut steps := 0
  while !work.isEmpty && steps < 96 do
    steps := steps + 1
    let (tokRaw, atPc, underShift, underMask31) := work[work.size - 1]!
    work := work.pop
    let tok := trimS tokRaw
    if tok == "%warpid" || tok == "%tid.y" || tok == "%tid.z" ||
       tok == "%ntid.x" || tok == "%ntid.y" || tok.startsWith "%ctaid" then
      multiWarp := true
      continue
    if let some d := k.smemDecls[tok]? then
      if d.isExtern then sawExtern := true
      else
        match foundSym? with
        | none => foundSym? := some d
        | some prev => if prev.name != d.name then ambiguous := true
      continue
    if tok.startsWith "[" && tok.endsWith "]" then
      let (r2, _) := parseAddrBracket tok
      work := work.push (r2, atPc, underShift, underMask31)
      continue
    if tok == "%tid.x" then
      if underShift then tidXWarp := true
      if !underMask31 then unmaskedTidX := true
      continue
    if (parseIntConst? tok).isSome || tok == "%laneid" then continue
    for dPc in reachingDefs k allDefs cfg tok atPc do
      if visitedStates.contains (dPc, underShift, underMask31) then continue
      visitedStates := visitedStates.insert (dPc, underShift, underMask31)
      let d := k.insts[dPc]!
      let dop := d.opcode
      let bop := fastBeforeDot dop
      if (decodePtxMov? dop d.srcs).isSome || (decodePtxCvt? dop d.srcs).isSome ||
         decodePtxCvtaShared? dop d.srcs || (decodePtxSelp? dop d.srcs).isSome ||
         (decodePtxMad? dop d.srcs).isSome || isExactPtxBfeU32 dop d.srcs ||
         isExactPtxBfiB32 dop d.srcs || isExactPtxLop3B32 dop d.srcs ||
         (decodePtxShfB32? dop d.srcs).isSome || isExactPtxPrmtB32 dop d.srcs ||
         (decodePtxBinOp? dop d.srcs).isSome || (decodePtxUnOp? dop d.srcs).isSome ||
         (decodePtxShflB32? dop d.srcs).isSome then
        let lim := if bop == "selp" then min 2 d.srcs.size
                   else if bop == "lop3" then min 3 d.srcs.size
                   else if bop == "shf" then min 2 d.srcs.size
                   else if (decodePtxShflB32? dop d.srcs).isSome then min 2 d.srcs.size
                   else if isExactPtxPrmtB32 dop d.srcs then min 3 d.srcs.size
                   else d.srcs.size
        -- Detect warp-ID extraction from `%tid.x` (`shr.u32 %r, %tid.x, 3/4/5`, `div`, `bfe` of bits ≥ 5),
        -- resetting `underShift` and setting `underMask31` if `%tid.x` was masked to lane bits (`& 31` / `% 32`).
        let isLaneMasked : Bool :=
          if bop == "and" && d.srcs.size ≥ 2 then
            let m0 := parseIntConst? (trimS d.srcs[0]!)
            let m1 := parseIntConst? (trimS d.srcs[1]!)
            match m0, m1 with
            | some m, _ => m ≥ 0 && m ≤ 31
            | _, some m => m ≥ 0 && m ≤ 31
            | _, _ => false
          else if bop == "rem" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some m => m > 0 && m ≤ 32
            | none => false
          else false
        let childMask31 : Bool := underMask31 || isLaneMasked
        let childShift : Bool :=
          if isLaneMasked then false
          else if bop == "shr" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some sh => if sh ≥ 1 then true else underShift
            | none => true
          else if bop == "div" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some dv => if dv ≥ 2 then true else underShift
            | none => true
          else if bop == "bfe" && d.srcs.size ≥ 3 then
            match parseIntConst? (trimS d.srcs[1]!), parseIntConst? (trimS d.srcs[2]!) with
            | some pos, some len => if pos + len > 5 then true else underShift
            | _, _ => true
          else underShift
        for si in [0:lim] do
          let sShift := if (bop == "shr" || bop == "div" || bop == "bfe") && si > 0 then underShift else childShift
          let sMask31 := if (bop == "shr" || bop == "div" || bop == "bfe" || bop == "rem") && si > 0 then underMask31 else childMask31
          work := work.push (d.srcs[si]!, dPc, sShift, sMask31)
  return (if !sawExtern && !ambiguous then foundSym? else none, multiWarp, tidXWarp, unmaskedTidX)

/-- Resolved state space for a generic-space PTX memory instruction (`ld.*`/`st.*`/`atom.*`/`red.*`). -/
inductive GenericSpace where
  | shared
  | nonShared
  | unresolved
  deriving Repr, BEq, DecidableEq

def cpAsyncAccessInfo (op : String) (srcs : Array String) : (Nat × AccessWidth) :=
  let fallback := if op.startsWith "cp.async.cg.shared" then 16 else 4
  let sz := match srcs[2]? with
    | some tok => (parsePtxNat? tok).getD fallback
    | none     => fallback
  if sz == 16 then (16, .b128)
  else if sz == 8 then (8, .b64)
  else (4, .b32)

/-- Four-value conservative address-provenance lattice for generic-space PTX memory instructions:
    - `scalar`: provably non-pointer integer/index offset (`%tid.*`, literal, 8/16/32-bit `ld.param`)
    - `nonSharedPtr`: provably non-shared pointer (`cvta.global/local/const/param`, or 64-bit
      `ld.param` of a non-shared/plain64 `.entry` parameter)
    - `shared`: may alias `.shared` (`.shared` symbol, `cvta.shared`/`cvta.to.shared`, `.ptr .shared` param)
    - `unknown`: unrecognized opcode, missing def, cycle, predicated non-shared def, or fuel exhaustion.
    Crucially, `unknown` and `shared` ALWAYS dominate `nonSharedPtr` under both path joins and
    arithmetic combination so an unrecognized pointer op + a parameter offset NEVER produces `.nonShared`. -/
private inductive PtrProv where
  | scalar
  | nonSharedPtr
  | shared
  | unknown
  deriving Repr, BEq, DecidableEq, Inhabited

private def joinPtrProv : PtrProv → PtrProv → PtrProv
  | .shared, _ | _, .shared => .shared
  | .unknown, _ | _, .unknown => .unknown
  | .nonSharedPtr, .nonSharedPtr => .nonSharedPtr
  | .scalar, .scalar => .scalar
  | _, _ => .unknown

private def combineAddPtrProv : PtrProv → PtrProv → PtrProv
  | .shared, _ | _, .shared => .shared
  | .unknown, _ | _, .unknown => .unknown
  | .nonSharedPtr, .scalar | .scalar, .nonSharedPtr => .nonSharedPtr
  | .scalar, .scalar => .scalar
  | .nonSharedPtr, .nonSharedPtr => .unknown

private def combineBitOrMulPtrProv : PtrProv → PtrProv → PtrProv
  | .shared, _ | _, .shared => .shared
  | .scalar, .scalar => .scalar
  | _, _ => .unknown

private partial def evalPtrProv (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (tokRaw : String) (atPc : Nat) (visited : Std.HashSet Nat) (fuel : Nat) : PtrProv := Id.run do
  if fuel == 0 then return .unknown
  let tok := trimS tokRaw
  if tok.isEmpty then return .unknown
  let (baseTok, _) := parseAddrBracket tok
  if k.smemDecls.contains tok || k.smemDecls.contains baseTok then
    return .shared
  if tok.startsWith "[" && tok.endsWith "]" then
    return evalPtrProv k cfg allDefs baseTok atPc visited (fuel - 1)
  if (parseIntConst? tok).isSome || tok == "%tid.x" || tok == "%laneid" ||
     tok == "%warpid" || tok == "%tid.y" || tok == "%tid.z" ||
     tok == "%ntid.x" || tok == "%ntid.y" || tok == "%ntid.z" ||
     tok.startsWith "%ctaid" || tok.startsWith "%nctaid" then
    return .scalar
  let rdefs := reachingDefs k allDefs cfg baseTok atPc
  if rdefs.isEmpty then return .unknown
  let mut acc? : Option PtrProv := none
  for dPc in rdefs do
    let dProv : PtrProv :=
      if visited.contains dPc then .unknown
      else
        let visited' := visited.insert dPc
        let d := k.insts[dPc]!
        let dop := d.opcode
        let bop := fastBeforeDot dop
        let rawProv : PtrProv :=
          if dop.startsWith "cvta.to.shared" || dop.startsWith "cvta.shared" then
            .shared
          else if dop.startsWith "cvta.global" || dop.startsWith "cvta.to.global" ||
                  dop.startsWith "cvta.local" || dop.startsWith "cvta.to.local" ||
                  dop.startsWith "cvta.const" || dop.startsWith "cvta.to.const" ||
                  dop.startsWith "cvta.param" || dop.startsWith "cvta.to.param" then
            .nonSharedPtr
          else if dop.startsWith "ld.param" then
            let isSmallScalar :=
              hasSub dop ".u32" || hasSub dop ".s32" || hasSub dop ".b32" ||
              hasSub dop ".u16" || hasSub dop ".s16" || hasSub dop ".b16" ||
              hasSub dop ".u8" || hasSub dop ".s8" || hasSub dop ".b8" ||
              hasSub dop ".f32" || hasSub dop ".f16"
            let is64 := hasSub dop ".u64" || hasSub dop ".b64" || hasSub dop ".s64"
            if d.srcs.isEmpty then .unknown
            else
              let (pname, _) := parseAddrBracket d.srcs[0]!
              if pname.startsWith "%" then .unknown
              else if isSmallScalar then
                match k.paramSpaces[pname]? with
                | some "shared" => .shared
                | _ => .scalar
              else if is64 then
                match k.paramSpaces[pname]? with
                | some "shared" => .shared
                | some "nonshared" => .nonSharedPtr
                | some "scalar" => .scalar
                | _ => .unknown
              else .unknown
          else if (bop == "mov" || bop == "cvt") && d.srcs.size == 1 then
            evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1)
          else if (bop == "neg" || bop == "abs" || bop == "not") && d.srcs.size == 1 then
            match evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1) with
            | .shared => .shared
            | .scalar => .scalar
            | _ => .unknown
          else if bop == "selp" && d.srcs.size ≥ 2 then
            let p0 := evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1)
            let p1 := evalPtrProv k cfg allDefs d.srcs[1]! dPc visited' (fuel - 1)
            joinPtrProv p0 p1
          else if (bop == "add" || bop == "sub") && d.srcs.size ≥ 2 then
            let p0 := evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1)
            let p1 := evalPtrProv k cfg allDefs d.srcs[1]! dPc visited' (fuel - 1)
            combineAddPtrProv p0 p1
          else if (bop == "shl" || bop == "shr" || bop == "and" || bop == "or" || bop == "xor" ||
                   bop == "mul" || bop == "div" || bop == "rem" || bop == "min" || bop == "max") && d.srcs.size ≥ 2 then
            let p0 := evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1)
            let p1 := evalPtrProv k cfg allDefs d.srcs[1]! dPc visited' (fuel - 1)
            combineBitOrMulPtrProv p0 p1
          else if (bop == "mad" || bop == "fma") && d.srcs.size ≥ 3 then
            let p0 := evalPtrProv k cfg allDefs d.srcs[0]! dPc visited' (fuel - 1)
            let p1 := evalPtrProv k cfg allDefs d.srcs[1]! dPc visited' (fuel - 1)
            let p2 := evalPtrProv k cfg allDefs d.srcs[2]! dPc visited' (fuel - 1)
            combineAddPtrProv (combineBitOrMulPtrProv p0 p1) p2
          else if (bop == "bfe" || bop == "bfi" || bop == "lop3" || bop == "shf" || bop == "prmt" || bop == "shfl") && d.srcs.size ≥ 1 then
            let lim := if bop == "lop3" then min 3 d.srcs.size
                       else if bop == "shf" || bop == "prmt" then min 2 d.srcs.size
                       else if bop == "shfl" then min 1 d.srcs.size
                       else d.srcs.size
            Id.run do
              let mut p : PtrProv := .scalar
              for si in [0:lim] do
                p := combineBitOrMulPtrProv p (evalPtrProv k cfg allDefs d.srcs[si]! dPc visited' (fuel - 1))
              return p
          else
            -- Any unrecognized opcode (`ld.global`, `ld.shared`, `call`, etc.) fails closed to `.unknown`.
            .unknown
        -- A predicated write may leave the previous register value intact on inactive lanes.
        if d.pred.isSome && rawProv != .shared then .unknown else rawProv
    acc? := some (match acc? with | none => dProv | some prev => joinPtrProv prev dProv)
  return acc?.getD .unknown

/-- Strict conservative may-alias classifier for generic-space PTX memory instructions
    (`ld.*`/`st.*`/`atom.*`/`red.*` without explicit state-space qualifier).
    Returns `.nonShared` ONLY when every reaching def-use chain terminates in a proven
    non-shared pointer combined exclusively with non-pointer scalar offsets. Any `.shared`
    provenance (including `.param .u64 .ptr .shared`) returns `.shared`; any unrecognized
    opcode, missing definition, cycle, bare `.ptr` param, or budget exhaustion fails closed
    to `.unresolved`. -/
def classifyGenericAddrSpace (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (instIdx : Nat) : GenericSpace :=
  if instIdx ≥ k.insts.size then .unresolved
  else
    let ins0 := k.insts[instIdx]!
    if ins0.srcs.isEmpty then .unresolved
    else
      match evalPtrProv k cfg allDefs ins0.srcs[0]! instIdx {} 48 with
      | .shared       => .shared
      | .nonSharedPtr => .nonShared
      | .scalar       => .unresolved
      | .unknown      => .unresolved

def loopTripBoundForSlot? (cfg : PtxCfg) (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (atPc slotIdx : Nat) : Option Nat := Id.run do
  let order := enclosingLoopHeaders cfg atPc
  if slotIdx ≥ order.size then return none
  let targetHdr := order[slotIdx]!
  let mut best? : Option Nat := none
  for (_, info) in loopIvs.toList do
    if info.hdrBb == targetHdr then
      if let some tb := info.tripBound then
        best? := some (match best? with | some b => min b tb | none => tb)
  return best?

/-! ### 5. Active-Lane Predicate Mask Analyzer (`@%p`, `elect.sync`, `setp`, skip `bra`) -/

partial def sliceLocalVal32 (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (defPc : Nat) (tok0 : String)
    (constArgs : List (String × Nat) := []) (depth : Nat := 0)
    (warpIdx : Nat := 0) : Option (Array UInt32) := Id.run do
  if depth > 24 then return none
  let t := trimS tok0
  if let some cv := lookupConstArg? constArgs t then
    return some (Array.replicate 32 (UInt32.ofNat (cv % 0x100000000)))
  if let some iv := parseIntConst? t then
    let u := UInt32.ofNat ((iv % (0x100000000 : Int)).toNat)
    return some (Array.replicate 32 u)
  if t == "%tid.x" || t == "%tid.y" || t == "%tid.z" then
    let ny := max 1 (k.ntidY?.getD 1)
    let nz := max 1 (k.ntidZ?.getD 1)
    match k.ntidX? with
    | some nx =>
        if nx > 0 && (ny > 1 || nz > 1) then
          if t == "%tid.x" then
            return some (mapLanes32 fun l => UInt32.ofNat ((warpIdx * 32 + l) % nx))
          else if t == "%tid.y" then
            return some (mapLanes32 fun l => UInt32.ofNat (((warpIdx * 32 + l) / nx) % ny))
          else
            return some (mapLanes32 fun l => UInt32.ofNat ((warpIdx * 32 + l) / (nx * ny)))
        else if t == "%tid.x" then
          return some (mapLanes32 fun l => UInt32.ofNat (warpIdx * 32 + l))
        else
          return some (Array.replicate 32 0)
    | none =>
        if t == "%tid.x" then
          return some (mapLanes32 fun l => UInt32.ofNat (warpIdx * 32 + l))
        else
          return none
  if t == "%laneid" then
    return some (mapLanes32 UInt32.ofNat)
  if t == "%warpid" then
    return none
  -- Reject loop-carried registers (defined both before and at/after `defPc` inside a loop)
  let candsAll := allDefs.getD t #[]
  if defPc < cfg.loopPcs.size && cfg.loopPcs[defPc]! &&
     candsAll.any (fun pc2 => pc2 ≥ defPc && pc2 < cfg.loopPcs.size && cfg.loopPcs[pc2]!) then
    return none
  let rdefs := reachingDefs k allDefs cfg t defPc
  if rdefs.size != 1 then return none
  let dPc := rdefs[0]!
  let si := k.insts[dPc]!
  if si.isLabel || si.pred.isSome then return none
  let dop := si.opcode
  let ev (x : String) := sliceLocalVal32 k cfg allDefs dPc x constArgs (depth + 1) warpIdx
  if let some sd0 := si.dst then
    if sd0.contains '|' then
      let parts := sd0.splitOn "|"
      let primary := match parts with | h :: _ => trimS h | [] => ""
      if primary == t then
        if let some mode := decodePtxShflB32? dop si.srcs then
          match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
          | some vsrc, some voff, some vcl =>
              return some (mapLanes32 (fun i =>
                let srcL := evalPtxShflLane mode i voff[i]!.toNat vcl[i]!.toNat
                vsrc[srcL % 32]!))
          | _, _, _ => return none
      return none
  if dop.startsWith "ld.param" && si.srcs.size > 0 then
    match resolvePtxParamLoad? si (some t) with
    | none => return none
    | some (pname, effOff, fullPname, tyTag) =>
        let allParams := kernelParamBaseNames k
        match constArgs.find? (fun (nm, _) => matchPtxParamArg allParams fullPname pname effOff nm) with
        | some (_, cv) => return some (Array.replicate 32 (UInt32.ofNat (narrowParamConst tyTag cv)))
        | none => return none
  else if let some movW := decodePtxMov? dop si.srcs then
    match si.dst.bind parsePtxRegTuple? with
    | some dstElems =>
        match findStrIdx dstElems t, ev si.srcs[0]! with
        | some 0, some va =>
            if movW == 32 && dstElems.size == 2 then
              return some (va.map (evalPtxUnOp .zext16))
            else if movW == 64 && dstElems.size == 2 then return some va
            else return none
        | some 1, some va =>
            if movW == 32 && dstElems.size == 2 then
              return some (va.map (fun x => evalPtxBinOp .shr x 16))
            else return none
        | _, _ => return none
    | none =>
        match parsePtxRegTuple? si.srcs[0]! with
        | some srcElems =>
            if srcElems.size == 2 && movW == 32 then
              match ev srcElems[0]!, ev srcElems[1]! with
              | some vlo, some vhi =>
                  return some (mapLanes32 fun i =>
                    evalPtxUnOp .zext16 vlo[i]! ||| (evalPtxUnOp .zext16 vhi[i]! <<< 16))
              | _, _ => return none
            else if srcElems.size == 2 && movW == 64 then
              return ev srcElems[0]!
            else return none
        | none =>
            match ev si.srcs[0]! with
            | some va => return some (if movW == 16 then va.map (evalPtxUnOp .zext16) else va)
            | none => return none
  else if let some cvtInfo := decodePtxCvt? dop si.srcs then
    match ev si.srcs[0]! with
    | some va =>
        let ext := match cvtInfo.extOp? with
          | some uOp => va.map (evalPtxUnOp uOp)
          | none => va
        if cvtInfo.dstWidth == 16 then
          return some (ext.map (evalPtxUnOp (if cvtInfo.dstSigned then .sext16 else .zext16)))
        else if cvtInfo.dstWidth == 8 then
          return some (ext.map (evalPtxUnOp (if cvtInfo.dstSigned then .sext8 else .zext8)))
        else return some ext
    | none => return none
  else if let some binInfo := decodePtxBinOp? dop si.srcs then
    match ev si.srcs[0]!, ev si.srcs[1]! with
    | some va0, some vb0 =>
        let (va, vb) :=
          if binInfo.is16BitSignedIn then
            (va0.map (evalPtxUnOp .sext16), vb0.map (evalPtxUnOp .sext16))
          else if binInfo.is16BitUnsignedIn then
            (va0.map (evalPtxUnOp .zext16), vb0.map (evalPtxUnOp .zext16))
          else (va0, vb0)
        let bOp := binInfo.op
        let okDiv := (bOp != .div && bOp != .rem && bOp != .sdiv && bOp != .srem) || vb.all (fun x => x != 0)
        if okDiv then
          let res := mapLanes32 (fun i => evalPtxBinOp bOp va[i]! vb[i]!)
          return some (if binInfo.is16BitDst then res.map (evalPtxUnOp .zext16) else res)
        else return none
    | _, _ => return none
  else if let some madInfo := decodePtxMad? dop si.srcs then
    match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
    | some va, some vb, some vc =>
        let res := mapLanes32 (fun i => evalPtxBinOp madInfo.mulOp va[i]! vb[i]! + vc[i]!)
        return some (if madInfo.is16BitDst then res.map (evalPtxUnOp .zext16) else res)
    | _, _, _ => return none
  else if let some unInfo := decodePtxUnOp? dop si.srcs then
    match ev si.srcs[0]! with
    | some va =>
        let res :=
          if unInfo.is16BitSextIn then
            mapLanes32 (fun i => evalPtxUnOp .zext16 (evalPtxUnOp unInfo.op (evalPtxUnOp .sext16 va[i]!)))
          else if unInfo.is16BitDst then
            mapLanes32 (fun i => evalPtxUnOp .zext16 (evalPtxUnOp unInfo.op va[i]!))
          else
            mapLanes32 (fun i => evalPtxUnOp unInfo.op va[i]!)
        return some res
    | none => return none
  else if isExactPtxPrmtB32 dop si.srcs then
    match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
    | some va, some vb, some vs =>
        return some (mapLanes32 (fun i => evalPtxPrmt va[i]! vb[i]! vs[i]!))
    | _, _, _ => return none
  else if let some mode := decodePtxShflB32? dop si.srcs then
    match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
    | some vsrc, some voff, some vcl =>
        return some (mapLanes32 (fun i =>
          let srcL := evalPtxShflLane mode i voff[i]!.toNat vcl[i]!.toNat
          vsrc[srcL % 32]!))
    | _, _, _ => return none
  return none

/-- Evaluate a predicate register to `(mask32, isExact)`.
    `elect.sync` returns `(1, false)` to represent an arbitrary single elected lane (NOT
    necessarily lane 0): it is valid for direct positive single-lane guards `@%p`, while
    Boolean combinations (`or.pred`, `xor.pred`, `not.pred`) and negated guards `@!%p` soundly
    widen to `none` instead of assuming lane 0 was elected. -/
private partial def evalPtxPredMaskTagged (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (predReg : String) (beforePc : Nat)
    (depth : Nat := 0) (constArgs : List (String × Nat) := [])
    (warpIdx : Nat := 0) : Option (Nat × Bool) := Id.run do
  if depth > 12 then return none
  let preg := trimS predReg
  let candsAll := allDefs.getD preg #[]
  if beforePc < cfg.loopPcs.size && cfg.loopPcs[beforePc]! &&
     candsAll.any (fun pc2 => pc2 ≥ beforePc && pc2 < cfg.loopPcs.size && cfg.loopPcs[pc2]!) then
    return none
  let rdefs := reachingDefs k allDefs cfg preg beforePc
  if rdefs.size != 1 then return none
  let dPc := rdefs[0]!
  let ins := k.insts[dPc]!
  if ins.isLabel || ins.pred.isSome then return none
  let mut defNegDual := false
  if let some dRaw := ins.dst then
    let d := trimS dRaw
    if d.contains '|' then
      match d.splitOn "|" with
      | _ :: d1 :: _ =>
          if ins.opcode.startsWith "setp." && trimS d1 == preg then
            defNegDual := true
      | _ => pure ()
  let op := ins.opcode
  if isExactFullWarpElectSync op ins.srcs then return some (1, false)
  if op == "mov.pred" && ins.srcs.size == 1 then
    let s0 := trimS ins.srcs[0]!
    if s0 == "1" || s0 == "true" then return some (fullWarpMask32, true)
    if s0 == "0" || s0 == "false" then return some (0, true)
    return evalPtxPredMaskTagged k cfg allDefs s0 dPc (depth + 1) constArgs warpIdx
  if op == "not.pred" && ins.srcs.size == 1 then
    match evalPtxPredMaskTagged k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx with
    | some (m, true) => return some (fullWarpMask32 ^^^ (m &&& fullWarpMask32), true)
    | _ => return none
  if (op == "and.pred" || op == "or.pred" || op == "xor.pred") && ins.srcs.size == 2 then
    let m0? := evalPtxPredMaskTagged k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx
    let m1? := evalPtxPredMaskTagged k cfg allDefs ins.srcs[1]! dPc (depth + 1) constArgs warpIdx
    match m0?, m1? with
    | some (m0, true), some (m1, true) =>
        if op == "and.pred" then return some (m0 &&& m1, true)
        if op == "or.pred" then return some (m0 ||| m1, true)
        return some (m0 ^^^ m1, true)
    | some (m0, true), some (_, false) =>
        if op == "and.pred" then
          if m0 == 0 then return some (0, true) else return some (1, false)
        else if op == "or.pred" && (m0 &&& fullWarpMask32) == fullWarpMask32 then
          return some (fullWarpMask32, true)
        else return none
    | some (_, false), some (m1, true) =>
        if op == "and.pred" then
          if m1 == 0 then return some (0, true) else return some (1, false)
        else if op == "or.pred" && (m1 &&& fullWarpMask32) == fullWarpMask32 then
          return some (fullWarpMask32, true)
        else return none
    | some (_, false), some (_, false) =>
        if op == "and.pred" then return some (1, false) else return none
    | some (m0, ex0), none =>
        if op == "and.pred" && popcount32 m0 ≤ 1 then return some (m0, ex0)
        else if op == "or.pred" && ex0 && (m0 &&& fullWarpMask32) == fullWarpMask32 then return some (fullWarpMask32, true)
        else return none
    | none, some (m1, ex1) =>
        if op == "and.pred" && popcount32 m1 ≤ 1 then return some (m1, ex1)
        else if op == "or.pred" && ex1 && (m1 &&& fullWarpMask32) == fullWarpMask32 then return some (fullWarpMask32, true)
        else return none
    | none, none => return none
  if let some sp := decodePtxSetp? op ins.srcs then
    let some va0 := sliceLocalVal32 k cfg allDefs dPc ins.srcs[0]! constArgs 0 warpIdx | return none
    let some vb0 := sliceLocalVal32 k cfg allDefs dPc ins.srcs[1]! constArgs 0 warpIdx | return none
    let (va, vb) :=
      if sp.width == 16 then
        let ext := if sp.signed then PtxUnOp.sext16 else PtxUnOp.zext16
        (va0.map (evalPtxUnOp ext), vb0.map (evalPtxUnOp ext))
      else (va0, vb0)
    let mut mask : Nat := 0
    for i in [0:32] do
      if evalPtxCmpLane sp.cmpOp sp.signed va[i]! vb[i]! then
        mask := mask ||| (1 <<< i)
    if defNegDual then mask := fullWarpMask32 ^^^ (mask &&& fullWarpMask32)
    return some (mask, true)
  return none

partial def evalPtxPredMask (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (predReg : String) (beforePc : Nat)
    (depth : Nat := 0) (constArgs : List (String × Nat) := [])
    (warpIdx : Nat := 0) : Option Nat :=
  (evalPtxPredMaskTagged k cfg allDefs predReg beforePc depth constArgs warpIdx).map Prod.fst

/-- Evaluate a direct guard `@%p` / `@!%p` safely: negated `elect.sync` (`@!%p`) widens to `none`. -/
def evalPtxGuardToken (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (pr : String) (atPc : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : Option Nat :=
  let p := trimS pr
  let neg := p.startsWith "@!"
  let preg := if neg then fastSlice p 2 p.utf8ByteSize else fastSlice p 1 p.utf8ByteSize
  match evalPtxPredMaskTagged k cfg allDefs preg atPc 0 constArgs warpIdx with
  | some (pm, true) => some (if neg then fullWarpMask32 ^^^ (pm &&& fullWarpMask32) else pm)
  | some (pm, false) => if neg then none else some pm
  | none => none

def extractPtxSymPathsCached (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (alignedArgs : List (String × Nat))
    (constArgs : List (String × Nat))
    (siteLoopOrder : Array Nat)
    (defMemo : Std.HashMap Nat (Array SymPtxExpr))
    (instIdx : Nat) (maxPaths : Nat := 4) (budget : Nat := 2048)
    (warpIdx : Nat := 0) : Array SymPtxExpr × Std.HashMap Nat (Array SymPtxExpr) :=
  let ins := k.insts[instIdx]!
  if ins.srcs.isEmpty then (#[], defMemo)
  else
    let siteActiveMask : Nat :=
      if ins.opcode.startsWith "ldmatrix" || ins.opcode.startsWith "stmatrix" then
        match ptxAccessWidth ins.opcode with
        | .ldmatrix_x1 => 0xFF
        | .ldmatrix_x2 => 0xFFFF
        | _ => fullWarpMask32
      else fullWarpMask32
    let evalPred? := fun preg pc => evalPtxPredMask k cfg allDefs preg pc 0 constArgs warpIdx
    let (reg, off) := parseAddrBracket ins.srcs[0]!
    let (bp, stOut) := (slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder reg instIdx 0 maxPaths [] warpIdx siteActiveMask evalPred?).run
      { defMemo := defMemo, budget := budget }
    let out :=
      if off == 0 then bp
      else
        let op := if off > 0 then PtxBinOp.add else PtxBinOp.sub
        combinePaths op bp #[.const off.natAbs] maxPaths
    (out, stOut.defMemo)

/-- Collect dominating conditional branch guards `(brPc, predStr, isTakenEdge)` along the
    immediate-dominator chain above basic block `bbStart`. -/
def dominatingCondBranches (k : ParsedPtxKernel) (cfg : PtxCfg) (bbStart : Nat) :
    Array (Nat × String × Bool) := Id.run do
  let mut out : Array (Nat × String × Bool) := #[]
  if bbStart < cfg.blocks.size && cfg.bbIdom.size == cfg.blocks.size then
    let mut c := bbStart
    let mut steps := 0
    while c != 0 && c < cfg.blocks.size && steps < 256 do
      steps := steps + 1
      let id := cfg.bbIdom[c]!
      if id < 0 then break
      let p := id.toNat
      if p == c || p ≥ cfg.blocks.size then break
      let cBb := cfg.blocks[c]!
      let uniqueExternalFromP :=
        !cBb.preds.isEmpty &&
        cBb.preds.all (fun q => q == p || bbDominates cfg.bbIdom c q)
      if uniqueExternalFromP then
        let pBb := cfg.blocks[p]!
        if pBb.startPc < pBb.endPc then
          let brPc := pBb.endPc - 1
          let bi := k.insts[brPc]!
          if bi.opcode.startsWith "bra" && bi.pred.isSome && bi.srcs.size > 0 then
            if let some tgtPc := resolvePtxLabel? k brPc (trimS bi.srcs[0]!) then
              if tgtPc < cfg.pcToBb.size then
                let tgtBb := cfg.pcToBb[tgtPc]!
                let fallBb := p + 1
                if tgtBb != fallBb && (c == fallBb || c == tgtBb) then
                  out := out.push (brPc, trimS bi.pred.get!, c == tgtBb)
      c := p
  return out

/-- Under-approximate the set of lanes where predicate `predReg` is guaranteed `true`
    (used for sound upper-bound active-mask narrowing on fallthrough edges of `@%p bra`,
    since `¬(a ∨ b) ⊆ ¬b` even when `a` is unknown, e.g., `ty != 0 || tx >= 48`). -/
private partial def evalPtxPredMustTrue (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (predReg : String) (beforePc : Nat)
    (depth : Nat := 0) (constArgs : List (String × Nat) := [])
    (warpIdx : Nat := 0) : Nat := Id.run do
  if depth > 8 then return 0
  if let some (m, true) := evalPtxPredMaskTagged k cfg allDefs predReg beforePc depth constArgs warpIdx then
    return m &&& fullWarpMask32
  let preg := trimS predReg
  let rdefs := reachingDefs k allDefs cfg preg beforePc
  if rdefs.size != 1 then return 0
  let dPc := rdefs[0]!
  let ins := k.insts[dPc]!
  if ins.isLabel || ins.pred.isSome then return 0
  if ins.opcode == "or.pred" && ins.srcs.size == 2 then
    let a := evalPtxPredMustTrue k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx
    let b := evalPtxPredMustTrue k cfg allDefs ins.srcs[1]! dPc (depth + 1) constArgs warpIdx
    return (a ||| b) &&& fullWarpMask32
  if ins.opcode == "and.pred" && ins.srcs.size == 2 then
    let a := evalPtxPredMustTrue k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx
    let b := evalPtxPredMustTrue k cfg allDefs ins.srcs[1]! dPc (depth + 1) constArgs warpIdx
    return (a &&& b) &&& fullWarpMask32
  return 0

def computePtxBbMask (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (bbStart : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : Nat := Id.run do
  let mut mask := fullWarpMask32
  for (brPc, pr, isTaken) in dominatingCondBranches k cfg bbStart do
    match evalPtxGuardToken k cfg allDefs pr brPc constArgs warpIdx with
    | some taken =>
        let edgeMask := if isTaken then taken else fullWarpMask32 ^^^ (taken &&& fullWarpMask32)
        mask := mask &&& edgeMask
    | none =>
        if !isTaken && !pr.startsWith "@!" && pr.startsWith "@" then
          let preg := fastSlice pr 1 pr.utf8ByteSize
          let mustTaken := evalPtxPredMustTrue k cfg allDefs preg brPc 0 constArgs warpIdx
          if mustTaken != 0 then
            mask := mask &&& (fullWarpMask32 ^^^ (mustTaken &&& fullWarpMask32))
      if mask == 0 then return 0
  return mask

/-- Collect predicated `exit`/`ret` instructions strictly preceding `pcI` within `pcI`'s basic block
    or inside any strictly dominating basic block along `cfg.bbIdom`. Each entry `(exPc, predStr)`
    deactivates lanes where `predStr` holds, so surviving lanes at `pcI` satisfy `¬ predStr`. -/
def dominatingPredExits (k : ParsedPtxKernel) (cfg : PtxCfg) (pcI : Nat) :
    Array (Nat × String) := Id.run do
  let mut out : Array (Nat × String) := #[]
  if pcI ≥ cfg.pcToBb.size || cfg.bbIdom.size != cfg.blocks.size then return out
  let bbStart := cfg.pcToBb[pcI]!
  if bbStart ≥ cfg.blocks.size then return out
  let isPredExit (ins : RawPtxInst) : Bool :=
    !ins.isLabel && ins.pred.isSome &&
    (ins.opcode == "exit" || ins.opcode.startsWith "exit." ||
     ins.opcode == "ret" || ins.opcode.startsWith "ret.")
  -- Same-block predicated exits before `pcI`
  let curBb := cfg.blocks[bbStart]!
  for pc in [curBb.startPc : min pcI curBb.endPc] do
    let ins := k.insts[pc]!
    if isPredExit ins then
      out := out.push (pc, trimS ins.pred.get!)
  -- Strictly dominating blocks
  let mut c := bbStart
  let mut steps := 0
  while c != 0 && c < cfg.blocks.size && steps < 256 do
    steps := steps + 1
    let id := cfg.bbIdom[c]!
    if id < 0 then break
    let p := id.toNat
    if p == c || p ≥ cfg.blocks.size then break
    let pBb := cfg.blocks[p]!
    for pc in [pBb.startPc : pBb.endPc] do
      let ins := k.insts[pc]!
      if isPredExit ins then
        out := out.push (pc, trimS ins.pred.get!)
    c := p
  return out

def computePtxActiveMaskCached (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (bbCache : Std.HashMap (Nat × Nat) Nat) (pcI : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) :
    Nat × Std.HashMap (Nat × Nat) Nat := Id.run do
  let mut cache := bbCache
  let bb := if pcI < cfg.pcToBb.size then cfg.pcToBb[pcI]! else 0
  let bbMask ← match cache[(bb, warpIdx)]? with
    | some m => pure m
    | none =>
        let m := computePtxBbMask k cfg allDefs bb constArgs warpIdx
        cache := cache.insert (bb, warpIdx) m
        pure m
  let mut mask := bbMask
  -- Account for dominating predicated `exit`/`ret` instructions (surviving lanes are `¬ taken`)
  if mask != 0 then
    for (exPc, pr) in dominatingPredExits k cfg pcI do
      if let some exited := evalPtxGuardToken k cfg allDefs pr exPc constArgs warpIdx then
        mask := mask &&& (fullWarpMask32 ^^^ (exited &&& fullWarpMask32))
        if mask == 0 then break
  if mask != 0 then
    let ins := k.insts[pcI]!
    if let some p0 := ins.pred then
      if let some pm := evalPtxGuardToken k cfg allDefs p0 pcI constArgs warpIdx then
        mask := mask &&& pm
  return (mask, cache)

/-- True when `pcI` is guarded by an `@p` instruction predicate or a dominating conditional
    branch `@p bra` whose lane mask could not be statically narrowed below `fullWarpMask32`. -/
def hasUnresolvedPtxGuard (k : ParsedPtxKernel) (cfg : PtxCfg)
    (pcI : Nat) (activeMask : Nat) : Bool :=
  if activeMask != fullWarpMask32 then false
  else if k.insts[pcI]!.pred.isSome then true
  else if !(dominatingPredExits k cfg pcI).isEmpty then true
  else if pcI < cfg.pcToBb.size then !(dominatingCondBranches k cfg cfg.pcToBb[pcI]!).isEmpty
  else false

/-- True when a PTX register/operand slice is provably CTA/warp-uniform (independent of `%tid.*`,
    `%laneid`, and non-uniform loads), so a guard built from it is all-or-nothing (`0xFFFFFFFF`
    or `0`) and can never create a sparse `allQuadsLe2` active-lane mask.
    Tracks `visitedPcs` to soundly reject cyclic/in-place self-updates (`and.b32 %r4, %r4, 1`)
    rather than assuming self-references are uniform. -/
private partial def ptxOperandIsWarpUniform (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (tok : String) (usePc depth : Nat)
    (visitedPcs : Std.HashSet Nat := {}) : Bool :=
  if depth > 12 then false
  else
    let t := trimS tok
    if t == "%tid.x" || t == "%tid.y" || t == "%tid.z" || t == "%laneid" then false
    else if t == "%warpid" || t == "%ctaid.x" || t == "%ctaid.y" || t == "%ctaid.z" ||
            t == "%ntid.x" || t == "%ntid.y" || t == "%ntid.z" ||
            t == "%nctaid.x" || t == "%nctaid.y" || t == "%nctaid.z" then true
    else if (parseIntConst? t).isSome then true
    else if !t.startsWith "%" then true
    else
      let rdefs := reachingDefs k allDefs cfg t usePc
      if rdefs.isEmpty then false
      else rdefs.all fun dPc =>
        if dPc ≥ k.insts.size || visitedPcs.contains dPc then false
        else
          let vis' := visitedPcs.insert dPc
          let ins := k.insts[dPc]!
          if ins.pred.isSome then false
          else
            let op := ins.opcode
            if op.startsWith "ld.param" then
              ins.srcs.all fun s =>
                let (pname, _) := parseAddrBracket s
                !pname.startsWith "%"
            else if op.startsWith "ld.const" then
              ins.srcs.all fun s =>
                let (baseTok, _) := parseAddrBracket s
                ptxOperandIsWarpUniform k cfg allDefs baseTok dPc (depth + 1) vis'
            else if decodePtxShflB32? op ins.srcs == some .idx then
              -- Full-warp broadcast `shfl.sync.idx.b32 d, src, constLane, 0x1f, 0xffffffff`
              -- produces an identical value on all 32 lanes regardless of `src`.
              match parseIntConst? ins.srcs[1]!, parseIntConst? ins.srcs[2]! with
              | some laneC, some clampC =>
                  laneC ≥ 0 && laneC < 32 && ((clampC.toNat &&& 0x1F) == 0x1F) && (((clampC.toNat >>> 8) &&& 0x1F) == 0)
              | _, _ => false
            else if (decodePtxMov? op ins.srcs).isSome || (decodePtxCvt? op ins.srcs).isSome ||
                    decodePtxCvtaShared? op ins.srcs || (decodePtxBinOp? op ins.srcs).isSome ||
                    (decodePtxMad? op ins.srcs).isSome || (decodePtxUnOp? op ins.srcs).isSome ||
                    (decodePtxSetp? op ins.srcs).isSome || (decodePtxSelp? op ins.srcs).isSome ||
                    isExactPtxBfeU32 op ins.srcs || isExactPtxBfiB32 op ins.srcs ||
                    isExactPtxLop3B32 op ins.srcs || op == "not.pred" || op == "and.pred" ||
                    op == "or.pred" || op == "xor.pred" || op == "mov.pred" then
              ins.srcs.all fun s =>
                ptxOperandIsWarpUniform k cfg allDefs s dPc (depth + 1) vis'
            else false

/-- Classify the cause of any unresolved non-uniform guard at `pcI`:
    `"direct_pred"` | `"pred_exit"` | `"cond_branch"` | `"none"`. -/
def unresolvedPtxGuardCause (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (pcI : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : String := Id.run do
  let checkPred (pr : String) (atPc : Nat) : Bool :=
    let p := trimS pr
    let neg := p.startsWith "@!"
    let preg := if neg then fastSlice p 2 p.utf8ByteSize else fastSlice p 1 p.utf8ByteSize
    if (evalPtxGuardToken k cfg allDefs pr atPc constArgs warpIdx).isNone then
      !ptxOperandIsWarpUniform k cfg allDefs preg atPc 0 {}
    else false
  if pcI < k.insts.size then
    if let some p0 := k.insts[pcI]!.pred then
      if checkPred p0 pcI then return "direct_pred"
    for (exPc, pr) in dominatingPredExits k cfg pcI do
      if checkPred pr exPc then return "pred_exit"
    if pcI < cfg.pcToBb.size then
      for (brPc, pr, _) in dominatingCondBranches k cfg cfg.pcToBb[pcI]! do
        if brPc < k.insts.size && !k.insts[brPc]!.opcode.startsWith "bra.uni" then
          if checkPred pr brPc then return "cond_branch"
  return "none"

/-- True whenever an instruction-level predicate guard `@p`/`@!p`, a dominating conditional
    branch `@p bra` (excluding explicit warp-uniform `bra.uni`), or a dominating predicated
    `exit`/`ret` at `pcI` failed static predicate resolution (`evalPtxGuardToken = none`) and
    is not provably warp-uniform, meaning the active mask at `pcI` is a conservative superset
    of an unknown dynamic subset mask that can trigger Hopper `allQuadsLe2` phase compaction. -/
def hasAnyUnresolvedPtxGuard (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (pcI : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : Bool :=
  unresolvedPtxGuardCause k cfg allDefs pcI constArgs warpIdx != "none"


end TileCert.Isa
