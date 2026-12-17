import type { DiffusionLayerTrace, DiffusionPassCheckpointData } from '../types';

// Only the query axis pages. K/V, their absolute positions and the score
// columns stay intact; attention scores have a separate stride per Q head.
export function queryWindow(cp: DiffusionPassCheckpointData, selected: number) {
  const total = cp.inputTokenIds.length;
  const start = Math.floor(Math.max(0, Math.min(selected, total - 1)) / 16) * 16;
  const end = Math.min(total, start + 16);
  const count = end - start;
  const rows = (a: Float32Array) => a.subarray(start * (a.length/total), end * (a.length/total));
  function trace(t: DiffusionLayerTrace): DiffusionLayerTrace {
    if (count === total) return t;
    const a = t.attention, s = t.swiglu;
    const scores = (data: Float32Array) => {
      const k = a.kvLen;
      const out = new Float32Array(data.length / total * count);
      for (let h = 0; h < data.length/(total*k); h++) {
        out.set(data.subarray((h*total+start)*k, (h*total+end)*k), h*count*k);
      }
      return out;
    };
    return {
      ...t, inputNorm: rows(t.inputNorm), postAttentionNorm: rows(t.postAttentionNorm),
      postAttentionResidual: rows(t.postAttentionResidual), output: rows(t.output),
      swiglu: { ...s, seqLen: count, gatePre: rows(s.gatePre), gateSilu: rows(s.gateSilu),
        upVal: rows(s.upVal), gated: rows(s.gated), output: rows(s.output) },
      attention: {
        ...a, seqLen: count, pastLen: a.pastLen + start,
        qPre: rows(a.qPre), kPre: rows(a.kPre), vNew: rows(a.vNew), qRot: rows(a.qRot),
        kRot: rows(a.kRot), qScaled: rows(a.qScaled), llama4Scales: rows(a.llama4Scales),
        scores: scores(a.scores), probs: scores(a.probs), attnConcat: rows(a.attnConcat),
        oProjBase: rows(a.oProjBase), loraHidden: a.loraHidden && rows(a.loraHidden),
        loraDelta: a.loraDelta && rows(a.loraDelta), output: rows(a.output),
      },
    };
  }
  const checkpoint = count === total ? cp : {
    ...cp, inputTokenIds: cp.inputTokenIds.subarray(start,end),
    cachePositions: cp.cachePositions.subarray(start,end), positionIds: cp.positionIds.subarray(start,end),
    residualCheckpoints: cp.residualCheckpoints.map(rows), finalNorm: rows(cp.finalNorm),
    logits: rows(cp.logits), probs: rows(cp.probs),
  };
  return { start, end, total, trace, checkpoint, row: selected - start,
    label: `Rows ${start+1}–${end} of ${total}` };
}
