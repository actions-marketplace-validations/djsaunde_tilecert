/-
  TileCert/Cli/SuggestFix.lean
  ============================
  Verified bank-conflict fix synthesis (swizzle, GF(2) XOR, and row-stride
  padding) plus Lean certificate theorem appending for PTX, SASS, and AMDGPU
  CLI audit subcommands.
-/

import TileCert.Hardware.OptimizerModel
import TileCert.Isa.PtxIsa
import TileCert.Isa.AmdIsa
import TileCert.Isa.SassIsa

namespace TileCert.Cli

open TileCert TileCert.Hardware TileCert.Isa

def accessWidthName : AccessWidth → String
  | .b8          => "b8"
  | .b16         => "b16"
  | .b32         => "b32"
  | .b64         => "b64"
  | .b128        => "b128"
  | .b256        => "b256"
  | .ldmatrix_x1 => "ldmatrix_x1"
  | .ldmatrix_x2 => "ldmatrix_x2"
  | .ldmatrix_x4 => "ldmatrix_x4"

def formatGf2XorExpr (g : AmdGf2Xor) : String :=
  let term1 := if g.mask1 == 0 then "" else s!"(row & {g.mask1})"
  let term2 := if g.mask2 == 0 then "" else
    if g.shift2 == 0 then s!"(row & {g.mask2})" else s!"((row >> {g.shift2}) & {g.mask2})"
  let core :=
    if term1.isEmpty then term2
    else if term2.isEmpty then term1
    else s!"({term1} ^ {term2})"
  let shifted := if g.outShift == 0 then core else s!"({core} << {g.outShift})"
  s!"off ^ ((({shifted}) & {g.colMask}) << {g.vecShift})  /* row = off >> {g.rowShift} */"

def detectAffineStride? {n : Nat} (hn : 2 ≤ n := by decide) (addrs : Fin n → Nat) : Option (Nat × Nat) := Id.run do
  let a0 := addrs ⟨0, by omega⟩
  let a1 := addrs ⟨1, by omega⟩
  if a1 ≤ a0 then return none
  let stride := a1 - a0
  for i in [2:n] do
    if h : i < n then
      if addrs ⟨i, h⟩ != a0 + i * stride then return none
  return some (a0, stride)

def suggestAmdPadStride? (arch : AmdGpuArch) (w : AmdLdsWidth) (addrs : Fin 64 → Nat)
    (kind : AccessKind := .load) : Option (Nat × Nat × Nat) := Id.run do
  if let some (a0, stride) := detectAffineStride? (by decide) addrs then
    for pad in [4, 8, 16] do
      let newAddr : Fin 64 → Nat := fun l => a0 + l.val * (stride + pad)
      if (fastMaskedAmdLdsStats arch kind w fullWaveMask64 newAddr).1 then
        return some (a0, stride, pad)
  return none

def suggestAmdFixStr (arch : AmdGpuArch) (w : AmdLdsWidth) (sampleAddrs : Array Nat) (bufBytes : Nat)
    (kind : AccessKind := .load) : Option String :=
  if sampleAddrs.size < 64 then none
  else
    let addrs : Fin 64 → Nat := fun l => sampleAddrs[l.val]?.getD 0
    let target : AmdOptTarget := match arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
    match optimizeAmdWave target w addrs bufBytes 0 kind with
    | some res =>
        match res.rewrite with
        | .identity => none
        | .swizzle sw => some s!"Swizzle<{sw.B},{sw.M},{sw.S}> (stalls CDNA3:{res.beforeStallsCdna3}->{res.afterStallsCdna3}, CDNA4:{res.beforeStallsCdna4}->{res.afterStallsCdna4})"
        | .gf2Xor g => some s!"GF2_XOR {formatGf2XorExpr g} (stalls CDNA3:{res.beforeStallsCdna3}->{res.afterStallsCdna3}, CDNA4:{res.beforeStallsCdna4}->{res.afterStallsCdna4})"
        | .rotating p v => some s!"ROTATING(period={p}, vecBytes={v})"
        | .pad p => some s!"PAD_BYTES(+{p}B)"
    | none =>
        match suggestAmdPadStride? arch w addrs kind with
        | some (_, stride, pad) => some s!"PAD_ROW_STRIDE(+{pad}B: stride {stride}B->{stride + pad}B, stalls->0)"
        | none => none

inductive SuggestedPtxFix where
  | swizzle (sw : Swizzle) (origMaxWay newMaxWay origExcess newExcess : Nat)
      (origAlloc? : Option Nat := none) (reqAllocBytes : Nat := 0)
  | padRowStride (base stride pad origMaxWay : Nat)
      (origAlloc? : Option Nat := none) (reqAllocBytes : Nat := 0)

def SuggestedPtxFix.origAlloc? : SuggestedPtxFix → Option Nat
  | .swizzle _ _ _ _ _ oa _ => oa
  | .padRowStride _ _ _ _ oa _ => oa

def SuggestedPtxFix.reqAllocBytes : SuggestedPtxFix → Nat
  | .swizzle _ _ _ _ _ _ ra => ra
  | .padRowStride _ _ _ _ _ ra => ra

def SuggestedPtxFix.inPlaceBoundsSafe (fx : SuggestedPtxFix) : Bool :=
  match fx.origAlloc? with
  | some cap => fx.reqAllocBytes ≤ cap
  | none => true

def accessKindName : AccessKind → String
  | .load   => "load"
  | .store  => "store"
  | .atomic => "atomic"

def suggestPtxFix? (archStr : String) (w : AccessWidth) (sampleAddrs : Array Nat)
    (kind : AccessKind := .load) (activeMask : Nat := fullWarpMask32)
    (forceCompacted : Bool := false)
    (evalVectors : Array (Nat × Array Nat) := #[])
    (allocBytes? : Option Nat := none) : Option SuggestedPtxFix := Id.run do
  if sampleAddrs.size < 32 then return none
  let vecs : Array (Nat × Array Nat) :=
    if evalVectors.isEmpty then #[(activeMask, sampleAddrs)] else evalVectors
  if vecs.any (fun (_, a) => a.size < 32) then return none
  let addrs : Fin 32 → Nat := fun l => sampleAddrs[l.val]?.getD 0
  let arch : GpuArch :=
    if archStr.startsWith "sm_10" || archStr.startsWith "sm_11" || archStr.startsWith "sm_12" then .sm100
    else if archStr.startsWith "sm_9" then .sm90
    else .sm80
  let ab := max 1 w.bytesPerAccess
  let passesHardwareModelVec (m : Nat) (cand : Array Nat) : Bool :=
    let useComp := w.loadCompacts kind m || (forceCompacted && w.canCompact kind)
    fastInValidatedNvidiaEnvelopeArr kind w m cand &&
    (fastMaskedBankStatsArrC kind w useComp m cand).1
  let maxEndOfVecs (f : Array Nat → Array Nat) : Nat := Id.run do
    let mut mx := 0
    for (m, aArr) in vecs do
      let cand := f aArr
      for l in [0:32] do
        if m.testBit l then
          let endB := cand[l]?.getD 0 + ab
          if endB > mx then mx := endB
    return mx
  let swizzlePassesAll (sw : Swizzle) : Bool :=
    vecs.all fun (m, aArr) =>
      let swArr : Array Nat := Array.ofFn (fun l : Fin 32 => sw.applyNat (aArr[l.val]?.getD 0))
      passesHardwareModelVec m swArr
  let fitsAlloc (reqB : Nat) : Bool :=
    match allocBytes? with
    | some cap => decide (reqB ≤ cap)
    | none => true
  -- Check swizzle candidates; prefer an in-place bounds-safe swizzle if one exists within `allocBytes?`.
  let rep := optimizeWarpSwizzle arch w addrs none kind
  let mut swFallback? : Option SuggestedPtxFix := none
  if rep.verifiedBcf then
    match rep.strategy with
    | .swizzle sw _ =>
        if swizzlePassesAll sw then
          let reqB := maxEndOfVecs (fun aArr => Array.ofFn (fun l : Fin 32 => sw.applyNat (aArr[l.val]?.getD 0)))
          let cand := SuggestedPtxFix.swizzle sw rep.origMaxWay rep.newMaxWay rep.origExcess rep.newExcess allocBytes? reqB
          if fitsAlloc reqB then
            return some cand
          else
            swFallback? := some cand
    | _ => pure ()
  -- If the primary swizzle exceeded `allocBytes?`, search valid candidate swizzles that fit strictly in-place.
  if allocBytes?.isSome && swFallback?.isSome then
    let origMw := warpMaxWay w addrs
    let origEx := (fastMaskedBankStatsArrC kind w (w.loadCompacts kind activeMask || (forceCompacted && w.canCompact kind)) activeMask sampleAddrs).2.2
    for b in [1, 2, 3] do
      for m in [2, 3, 4] do
        for s in [b, b + 1, b + 2, b + 3] do
          let sw : Swizzle := ⟨b, m, Int.ofNat s⟩
          if sw.Valid && swizzlePassesAll sw then
            let reqB := maxEndOfVecs (fun aArr => Array.ofFn (fun l : Fin 32 => sw.applyNat (aArr[l.val]?.getD 0)))
            if fitsAlloc reqB then
              return some (.swizzle sw origMw 1 origEx 0 allocBytes? reqB)
  -- Check row-stride padding across EVERY evaluated vector (requiring all vectors to share
  -- the same affine row-stride structure so padding never clears only a single sampled warp).
  let mut padFallback? : Option SuggestedPtxFix := none
  if let some (a0, stride) := detectAffineStride? (by decide) addrs then
    let allAffineSameStride := vecs.all fun (_, aArr) =>
      let fn : Fin 32 → Nat := fun l => aArr[l.val]?.getD 0
      match detectAffineStride? (by decide) fn with
      | some (_, st) => st == stride
      | none => false
    if allAffineSameStride then
      let origMw := warpMaxWay w addrs
      let minAlign := max 4 w.bytesPerAccess
      for pad in [4, 8, 16] do
        if pad % minAlign == 0 then
          let padPassesAll := vecs.all fun (m, aArr) =>
            let fn : Fin 32 → Nat := fun l => aArr[l.val]?.getD 0
            match detectAffineStride? (by decide) fn with
            | some (baseI, stI) =>
                let newAddr : Fin 32 → Nat := fun l => baseI + l.val * (stI + pad)
                let newArr : Array Nat := Array.ofFn newAddr
                checkBankConflictFree w newAddr && passesHardwareModelVec m newArr
            | none => false
          if padPassesAll then
            let reqB := maxEndOfVecs (fun aArr =>
              let fn : Fin 32 → Nat := fun l => aArr[l.val]?.getD 0
              match detectAffineStride? (by decide) fn with
              | some (baseI, stI) => Array.ofFn (fun l : Fin 32 => baseI + l.val * (stI + pad))
              | none => aArr)
            let cand := SuggestedPtxFix.padRowStride a0 stride pad origMw allocBytes? reqB
            if cand.inPlaceBoundsSafe then
              return some cand
            else if padFallback?.isNone then
              padFallback? := some cand
  return swFallback?.orElse (fun _ => padFallback?)

def formatSuggestedPtxFix (fx : SuggestedPtxFix) : String :=
  let allocNote :=
    match fx.origAlloc? with
    | some cap =>
        if fx.reqAllocBytes > cap then
          s!" [requires alloc >= {fx.reqAllocBytes}B; current {cap}B]"
        else ""
    | none => ""
  match fx with
  | .swizzle sw om nm oe ne _ _ =>
      s!"Swizzle<{sw.B},{sw.M},{sw.S}> (maxWay {om}->{nm}, excess {oe}->{ne}){allocNote}"
  | .padRowStride _ stride pad om _ _ =>
      s!"PAD_ROW_STRIDE(+{pad}B: stride {stride}B->{stride + pad}B, maxWay {om}->1){allocNote}"

def suggestPtxFixStr (archStr : String) (w : AccessWidth) (sampleAddrs : Array Nat)
    (kind : AccessKind := .load) (activeMask : Nat := fullWarpMask32)
    (forceCompacted : Bool := false)
    (evalVectors : Array (Nat × Array Nat) := #[])
    (allocBytes? : Option Nat := none) : Option String :=
  (suggestPtxFix? archStr w sampleAddrs kind activeMask forceCompacted evalVectors allocBytes?).map formatSuggestedPtxFix

def injectJsonFixes (baseJson : String) (fixes : List (String × Nat × String × String)) : String :=
  let fixObjs := fixes.map fun (kn, pc, op, fx) =>
    s!"\{\"kernel\":\"{jsonEscape kn}\",\"pc\":{pc},\"opcode\":\"{jsonEscape op}\",\"fix\":\"{jsonEscape fx}\"}"
  let arr := "[" ++ String.intercalate "," fixObjs ++ "]"
  if baseJson.endsWith "}" then
    (baseJson.dropEnd 1).toString ++ s!",\"suggested_fixes\":{arr}}"
  else baseJson

def injectJsonPtxFixes (baseJson : String) (fixes : List (String × Nat × String × SuggestedPtxFix)) : String :=
  let fixObjs := fixes.map fun (kn, pc, op, fx) =>
    let origField := match fx.origAlloc? with | some c => toString c | none => "null"
    s!"\{\"kernel\":\"{jsonEscape kn}\",\"pc\":{pc},\"opcode\":\"{jsonEscape op}\",\"fix\":\"{jsonEscape (formatSuggestedPtxFix fx)}\",\"in_place_bounds_safe\":{fx.inPlaceBoundsSafe},\"orig_alloc_bytes\":{origField},\"required_alloc_bytes\":{fx.reqAllocBytes}}"
  let arr := "[" ++ String.intercalate "," fixObjs ++ "]"
  if baseJson.endsWith "}" then
    (baseJson.dropEnd 1).toString ++ s!",\"suggested_fixes\":{arr}}"
  else baseJson

def appendNvidiaSuggestedFixCerts (certTxt : String) (endMarker label : String)
    (items : Array (Nat × String × String × Nat × String × AccessKind × AccessWidth × Nat × Bool × Array Nat × Array (Nat × Array Nat) × Option Nat)) : String := Id.run do
  let mut thms : Array String := #[]
  for (kIdx, kName, arch, pc, opcode, kind, effW, activeMask, forceComp, sampleAddrs, evalVecs, allocBytes?) in items do
    if let some fx := suggestPtxFix? arch effW sampleAddrs kind activeMask forceComp evalVecs allocBytes? then
      let vecs : Array (Nat × Array Nat) :=
        if evalVecs.isEmpty then #[(activeMask, sampleAddrs)] else evalVecs
      let wStr := accessWidthName effW
      let kStr := accessKindName kind
      let ab := max 1 effW.bytesPerAccess
      let kDoc := sanitizeCommentStr kName
      let opDoc := sanitizeCommentStr opcode
      let allocDoc :=
        match fx.origAlloc? with
        | some cap =>
            if fx.inPlaceBoundsSafe then s!", in-place bounds-safe within {cap}B"
            else s!", REQUIRES ALLOC GROWTH: >= {fx.reqAllocBytes}B (current {cap}B)"
        | none => s!", footprint <= {fx.reqAllocBytes}B"
      let boundCap :=
        match fx.origAlloc? with
        | some cap => if fx.inPlaceBoundsSafe then cap else fx.reqAllocBytes
        | none => fx.reqAllocBytes
      match fx with
      | .swizzle sw _ _ _ _ _ _ =>
          let nmBase := s!"k{kIdx}_pc{pc}_suggested_swizzle"
          let kLog : Nat := min sw.M (match effW with
            | .b8 => 0 | .b16 => 1 | .b32 => 2 | .b64 => 3 | .b256 => 5 | _ => 4)
          thms := thms.push s!"/-- Verified hardware-envelope-qualified suggested {label}fix for `{kDoc}` pc={pc} (`{opDoc}`): `Swizzle<{sw.B},{sw.M},{sw.S}>` ({vecs.size} evaluated vector(s){allocDoc}). -/"
          thms := thms.push s!"theorem {nmBase}_valid : (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).Valid := by decide"
          let mut vi := 0
          for (vMask, vAddrs) in vecs do
            let sfx := if vecs.size == 1 then "" else s!"_v{vi}"
            let nm := nmBase ++ sfx
            let maskExpr := if vMask == fullWarpMask32 then "fullWarpMask32" else toString vMask
            let useComp := effW.loadCompacts kind vMask || (forceComp && effW.canCompact kind)
            let addrList := (List.finRange 32).map (fun l => toString (vAddrs[l.val]?.getD 0))
            let arrStr := "#[" ++ String.intercalate ", " addrList ++ "]"
            if useComp then
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    CompactedBankConflictFree .{kStr} .{wStr} {maskExpr} (fun l : Fin 32 => (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!)) :="
              thms := thms.push s!"  (fastCompactedBankConflictFree_iff .{kStr} .{wStr} {maskExpr} _).mp (by decide)"
            else
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    ValidatedNvidiaBankConflictFree .{kStr} .{wStr} {maskExpr} (fun l : Fin 32 => (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!)) :="
              thms := thms.push s!"  (validatedNvidiaBankConflictFree_iff .{kStr} .{wStr} {maskExpr} _).mp (by decide)"
            thms := thms.push s!"theorem {nm}_alloc_bound :"
            thms := thms.push s!"    ∀ l : Fin 32, laneActive32 {maskExpr} l → (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!) + {ab} ≤ {boundCap} := by"
            thms := thms.push s!"  decide"
            thms := thms.push s!"/-- Certified hardware-envelope-qualified rewrite soundness (`ValidatedNvidiaBankConflictFree` + coordinated RAW semantics + 2^{kLog}-byte alignment + window-aligned footprint{allocDoc}). -/"
            let swLit := s!"(⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle)"
            let addrFn := s!"(fun l : Fin 32 => BitVec.ofNat 32 ({arrStr}[l.val]!))"
            thms := thms.push ("theorem " ++ nm ++ "_rewrite_sound {Val : Type} :")
            thms := thms.push s!"    ValidatedNvidiaBankConflictFree .{kStr} .{wStr} {maskExpr} (fun l : Fin 32 => ({swLit}.apply ({addrFn} l)).toNat) ∧"
            thms := thms.push s!"    (∀ (writes : List (BitVec 32 × Val)) (mem mem' : TileCert.Hardware.SmemState (BitVec 32) Val),"
            thms := thms.push s!"      (∀ a, mem' ({swLit}.apply a) = mem a) →"
            thms := thms.push s!"      ∀ b, TileCert.Hardware.writeBatch mem' (TileCert.Hardware.mapWrites {swLit}.apply writes) ({swLit}.apply b) = TileCert.Hardware.writeBatch mem writes b) ∧"
            thms := thms.push s!"    (∀ l : Fin 32, 2 ^ {kLog} ∣ ({swLit}.apply ({addrFn} l)).toNat ↔ 2 ^ {kLog} ∣ ({addrFn} l).toNat) ∧"
            thms := thms.push s!"    (∀ (m : Nat) (l : Fin 32), ({addrFn} l).toNat < m * 2 ^ {swLit}.windowBits →"
            thms := thms.push s!"      ({swLit}.apply ({addrFn} l)).toNat < m * 2 ^ {swLit}.windowBits) :="
            thms := thms.push s!"  TileCert.Hardware.certified_swizzle_rewrite_sound_validated (w := 32) (k := {kLog}) (Val := Val)"
            thms := thms.push s!"    ⟨{sw.B}, {sw.M}, {sw.S}⟩ (by decide) (by decide) .{kStr} .{wStr} {maskExpr}"
            thms := thms.push s!"    {addrFn} (by decide)"
            thms := thms.push ""
            vi := vi + 1
      | .padRowStride _ stride pad _ _ _ =>
          let nmBase := s!"k{kIdx}_pc{pc}_suggested_pad"
          thms := thms.push s!"/-- Verified hardware-envelope-qualified suggested {label}row-stride padding fix for `{kDoc}` pc={pc} (`{opDoc}`): +{pad}B ({vecs.size} evaluated vector(s){allocDoc}). -/"
          let mut vi := 0
          for (vMask, vAddrs) in vecs do
            let sfx := if vecs.size == 1 then "" else s!"_v{vi}"
            let nm := nmBase ++ sfx
            let maskExpr := if vMask == fullWarpMask32 then "fullWarpMask32" else toString vMask
            let useComp := effW.loadCompacts kind vMask || (forceComp && effW.canCompact kind)
            let baseI := vAddrs[0]?.getD 0
            if useComp then
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    CompactedBankConflictFree .{kStr} .{wStr} {maskExpr} (fun l : Fin 32 => {baseI} + l.val * {stride + pad}) :="
              thms := thms.push s!"  (fastCompactedBankConflictFree_iff .{kStr} .{wStr} {maskExpr} _).mp (by decide)"
            else
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    ValidatedNvidiaBankConflictFree .{kStr} .{wStr} {maskExpr} (fun l : Fin 32 => {baseI} + l.val * {stride + pad}) :="
              thms := thms.push s!"  (validatedNvidiaBankConflictFree_iff .{kStr} .{wStr} {maskExpr} _).mp (by decide)"
            thms := thms.push s!"theorem {nm}_alloc_bound :"
            thms := thms.push s!"    ∀ l : Fin 32, laneActive32 {maskExpr} l → {baseI} + l.val * {stride + pad} + {ab} ≤ {boundCap} := by"
            thms := thms.push s!"  decide"
            thms := thms.push ""
            vi := vi + 1
  if thms.isEmpty then return certTxt
  let withImport := certTxt.replace "import TileCert.Hardware.BankModel\n" "import TileCert.Hardware.BankModel\nimport TileCert.Hardware.OptimizerModel\nimport TileCert.Hardware.RewritePreservation\n"
  let body := String.intercalate "\n" thms.toList
  withImport.replace endMarker (body ++ endMarker)

def appendPtxSuggestedFixCerts (certTxt : String) (kernels : Array PtxKernelResult) (hotOnly : Bool) : String := Id.run do
  let mut items : Array (Nat × String × String × Nat × String × AccessKind × AccessWidth × Nat × Bool × Array Nat × Array (Nat × Array Nat) × Option Nat) := #[]
  let mut kIdx := 0
  for k in kernels do
    for s in k.sites do
      if !s.bankConflictFree && s.kind != .atomic && !s.hasUnresolvedPaths && s.impactTier != "likely-ptxas-fused" && (!hotOnly || s.inLoop) then
        items := items.push (kIdx, k.name, k.arch, s.pc, s.opcode, s.kind, s.effectiveWidth, s.activeMask, s.hasUnresolvedGuard, s.sampleAddrs, s.evaluatedVectors, s.allocBytes)
    kIdx := kIdx + 1
  appendNvidiaSuggestedFixCerts certTxt "end TileCert.Cert.Ptx" "" items

def appendSassSuggestedFixCerts (certTxt : String) (kernels : Array SassKernelResult) : String := Id.run do
  let mut items : Array (Nat × String × String × Nat × String × AccessKind × AccessWidth × Nat × Bool × Array Nat × Array (Nat × Array Nat) × Option Nat) := #[]
  let mut kIdx := 0
  for k in kernels do
    for s in k.sites do
      if s.resolved && !s.bankConflictFree && s.kind != .atomic && s.sampleAddrs.size == 32 then
        items := items.push (kIdx, k.name, k.arch, s.pc, s.opcode, s.kind, s.accessWidth, s.activeMask, s.compacted, s.sampleAddrs, s.evaluatedVectors, none)
    kIdx := kIdx + 1
  appendNvidiaSuggestedFixCerts certTxt "end TileCert.Cert.Sass" "SASS " items

def appendAmdSuggestedFixCerts (certTxt : String) (kernels : Array AmdKernelResult) (hotOnly : Bool) : String := Id.run do
  let mut thms : Array String := #[]
  let mut kIdx := 0
  for k in kernels do
    let archStr := match k.arch with | .cdna3 => ".cdna3" | .cdna4 => ".cdna4"
    let target : AmdOptTarget := match k.arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
    for s in k.sites do
      if !s.bankConflictFree && s.kind != .atomic && (!hotOnly || s.inLoop) && s.sampleAddrs.size ≥ 64 then
        let kDoc := sanitizeCommentStr k.name
        let kindCtor := match s.kind with | .store => ".store" | .atomic => ".atomic" | .load => ".load"
        let addrs : Fin 64 → Nat := fun l => s.sampleAddrs[l.val]?.getD 0
        if let some res := optimizeAmdWave target s.width addrs k.staticLdsBytes 0 s.kind then
          let wStr := match s.width with
            | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
            | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"
          let addrList := (List.finRange 64).map (fun l => toString (addrs l))
          let arrStr := "#[" ++ String.intercalate ", " addrList ++ "]"
          let nm := s!"k{kIdx}_pc{s.pc}_suggested_fix"
          match res.rewrite with
          | .swizzle sw =>
              thms := thms.push s!"/-- Verified suggested AMD LDS fix for `{kDoc}` pc={s.pc} (`{s.opcode}`, kind={kindCtor}): `Swizzle<{sw.B},{sw.M},{sw.S}>`. -/"
              thms := thms.push s!"theorem {nm}_valid : (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).Valid := by decide"
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    MaskedAmdLdsConflictFree {archStr} {kindCtor} {wStr} fullWaveMask64 (fun l : Fin 64 => (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!)) :="
              thms := thms.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archStr} {kindCtor} {wStr} fullWaveMask64 _).mp (by decide)"
              thms := thms.push ""
          | .gf2Xor g =>
              let gExpr := s!"(\{ rowShift := {g.rowShift}, vecShift := {g.vecShift}, mask1 := {g.mask1}, shift2 := {g.shift2}, mask2 := {g.mask2}, outShift := {g.outShift} } : AmdGf2Xor)"
              thms := thms.push s!"/-- Verified suggested AMD GF(2) XOR LDS fix for `{kDoc}` pc={s.pc} (`{s.opcode}`, kind={kindCtor}). -/"
              thms := thms.push s!"theorem {nm}_valid : {gExpr}.Valid := by decide"
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    MaskedAmdLdsConflictFree {archStr} {kindCtor} {wStr} fullWaveMask64 (fun l : Fin 64 => {gExpr}.apply ({arrStr}[l.val]!)) :="
              thms := thms.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archStr} {kindCtor} {wStr} fullWaveMask64 _).mp (by decide)"
              thms := thms.push ""
          | _ => pure ()
        else if let some (a0, stride, pad) := suggestAmdPadStride? k.arch s.width addrs s.kind then
          let wStr := match s.width with
            | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
            | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"
          let nm := s!"k{kIdx}_pc{s.pc}_suggested_fix"
          thms := thms.push s!"/-- Verified suggested AMD LDS row-stride padding fix for `{kDoc}` pc={s.pc} (`{s.opcode}`, kind={kindCtor}): +{pad}B. -/"
          thms := thms.push s!"theorem {nm}_bcf :"
          thms := thms.push s!"    MaskedAmdLdsConflictFree {archStr} {kindCtor} {wStr} fullWaveMask64 (fun l : Fin 64 => {a0} + l.val * {stride + pad}) :="
          thms := thms.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archStr} {kindCtor} {wStr} fullWaveMask64 _).mp (by decide)"
          thms := thms.push ""
    kIdx := kIdx + 1
  if thms.isEmpty then return certTxt
  let withImport := certTxt.replace "import TileCert.Hardware.AmdLdsModel\n" "import TileCert.Hardware.AmdLdsModel\nimport TileCert.Hardware.OptimizerModel\n"
  let body := String.intercalate "\n" thms.toList
  withImport.replace "end TileCert.Cert.AmdGpu" (body ++ "end TileCert.Cert.AmdGpu")

end TileCert.Cli
