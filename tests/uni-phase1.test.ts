import { describe, expect, it } from 'vitest';
import { createUniSession } from '../src/uni/session';
import { applyEditDualCfgLogits, createDefaultUniRuntimeBundle, prepareImageEditPrefix, runImageEditTrajectory } from '../src/uni/imageSampler';
import { createUniScenePreset } from '../src/uni/vision';
import { embedFixedPrefixTokens } from '../src/uni/codec';
import { embedUniTextTokens } from '../src/uni/forward';
import { stratifiedRandom } from '../src/uni/tree';

const bundle = createDefaultUniRuntimeBundle();
const edit = {
  sourceImage: createUniScenePreset('harbor_panorama_16x8'),
  promptTokenIds: [1, 10, 30, 36, 9],
};

describe('A: conditioning and sampling (HF 5db755a2)', () => {
  it('tests asymmetric scales with distinct M and V, zero identity and forbidden logits', () => {
    const a = (x: number) => new Float32Array([x, -Infinity]);
    for (const mode of ['legacy', 'independent', 'ip2p'] as const) {
      const mix = (t: number, i: number) =>
        applyEditDualCfgLogits(a(1), a(mode === 'ip2p' ? 4 : 3), a(7), mode, t, i);
      expect([...mix(0, 0)]).toEqual([7, -Infinity]);
      expect(mix(1.6, 2)[0]).toBeCloseTo({legacy: 2.6 * 13 / 3 - 1.6, independent: 24.6, ip2p: 17.8}[mode], 5);
    }
  });

  it('masks dropped content, preserving explicit unconditional and post-cutoff slots', () => {
    const m = prepareImageEditPrefix(bundle, {...edit, guidanceMode: 'ip2p'});
    const v = prepareImageEditPrefix(bundle, edit);
    expect(m.middleKind).toBe('image_only');
    expect(v.middleKind).toBe('vq_dropped');
    const mask = embedUniTextTokens([25], bundle.core);
    for (let j = 0; j < m.prefixLen; j++) {
      const packed = j >= 2 && j < 6;
      expect(m.perBranchRouting[1][j]).toBe(Number(packed));
      expect(v.perBranchRouting[1][j]).toBe(0);
      const row = (x: Float32Array) => x.slice(j*8, j*8+8);
      expect(row(m.perBranchEmbeds[0])).toEqual(mask);
      expect(row(m.perBranchEmbeds[1])).toEqual(packed ? row(m.perBranchEmbeds[2]) : mask);
      expect(row(v.perBranchEmbeds[1])).toEqual(packed ? mask : row(v.perBranchEmbeds[2]));
    }
    const explicit = prepareImageEditPrefix(bundle, {...edit, uncondPromptTokenIds: [1]});
    expect(explicit.perBranchEmbeds[0]).toEqual(embedUniTextTokens([1,...Array(10).fill(11)], bundle.core));
    const ends = prepareImageEditPrefix(bundle, {...edit, promptTokenIds: [1,11,30,11,9,11]});
    expect(ends.perBranchEmbeds[0]).toEqual(embedUniTextTokens([...Array(10).fill(25),9,11], bundle.core));
  });

  it('validates f32 scales before start, prefix and fork', () => {
    const s = createUniSession(bundle);
    const root = s.startBranch({taskMode:'image_edit'});
    for (const guidanceScaleImage of [-1,-2,-1+1e-10,Infinity,Number.MAX_VALUE]) {
      expect(() => prepareImageEditPrefix(bundle,{...edit, guidanceScaleImage})).toThrow();
      expect(() => s.startBranch({taskMode:'image_edit',guidanceScaleImage})).toThrow();
      expect(() => s.forkBranch(root.recordIds[0],{guidanceScaleImage})).toThrow();
    }
    expect(s.forkBranch(root.recordIds[0],{guidanceMode:'ip2p'}).prefixCache).not.toBe(root.prefixCache);
    expect(s.getActiveBranchId()).toBe('branch-2');
  });

  it('uses embedding-only gain and a whole-level shuffle', () => {
    const table = bundle.core.genEmbedding;
    expect(embedFixedPrefixTokens(table,8,'prod_exact')).toEqual(
      table.slice(259*8,263*8).map(x => x * Math.fround(.005357294692673304)));
    const order = stratifiedRandom(4,42,(cells: number[])=>cells.reverse());
    expect([...order.slice(4)]).toEqual([...Array(16).keys()].reverse().filter(x => !order.slice(0,4).includes(x)));
    expect([...stratifiedRandom(1)]).toEqual([0]);
  });

  for (const guidanceMode of ['legacy','independent','ip2p'] as const) {
    for (const gainPresetId of ['prod_exact','mini_default'] as const) {
      it('reconstructs every D5 round for ' + guidanceMode + '/' + gainPresetId, () => {
        const opts = {...edit,guidanceMode,gainPresetId,seed:4,retainFullLogitsOnSteps:true};
        const a = runImageEditTrajectory(bundle,{...opts,prefillMode:'hf_faithful'});
        const b = runImageEditTrajectory(bundle,{...opts,prefillMode:'elastic_pruned'});
        a.steps.forEach((step,i) => {
          expect(Buffer.compare(Buffer.from(step.guidedLogits!.buffer),Buffer.from(b.steps[i].guidedLogits!.buffer))).toBe(0);
          expect(step.proposals).toEqual(b.steps[i].proposals);
        });
        expect(a.finalMarkedCodes).toEqual(b.finalMarkedCodes);
        expect(a.decodedPaddedImage).toEqual(b.decodedPaddedImage);
        expect(a.outputImage).toEqual(b.outputImage);
      });
    }
  }
});

import { groundObjects } from '../src/uni/textSampler';
import { runUniForwardPass } from '../src/uni/forward';

describe('Ground rank uses the allowed raw logit, not softmax confidence', () => {
  for (const steps of [1, 2, 4] as const) for (const guard of [true, false]) {
    it('ranks raw scores: ' + steps + '/' + guard, () => {
      const promptTokenIds = [1,10,6];
      const sample = groundObjects(bundle.core, {
        promptTokenIds,tags:['cat','sun'],steps,imageWidth:16,imageHeight:16,enforceLocDomainGuard:guard,
      });
      const template = sample.assembledTemplateIds;
      const start = template.indexOf(25);
      const input = [...promptTokenIds,...template.slice(0,start)];
      const prefix = runUniForwardPass(bundle.core,{tokenIds:input,maskMode:'causal',useCache:true,computeTextHead:true});
      const slots = Array.from(sample.slotOffsetsInFullSequence, x => x-input.length);
      const suffix = template.slice(start);
      sample.stepTraces.forEach((trace,index) => {
        const logits = runUniForwardPass(bundle.core,{
          tokenIds:suffix,useCache:false,maskMode:'bidirectional',pastKvs:prefix.newKvs,pastRouting:prefix.routing,computeTextHead:true,
        }).textLogits!;
        const ranked = slots.flatMap((off,k) => {
          if (suffix[off]!==25) return [];
          const row = off===0 ? prefix.textLogits!.slice(-64) : logits.slice((off-1)*64,off*64);
          return [{k,score:Math.max(...(guard?row.slice(43,60):row))}];
        }).sort((a,b)=>b.score-a.score || a.k-b.k);
        const pick=ranked.slice(0,Math.ceil(ranked.length/(steps-index))).map(x=>x.k).sort((a,b)=>a-b);
        expect([...trace.unmaskedSlotIndices]).toEqual(pick);
        slots.forEach((off,k)=>{suffix[off]=trace.slotTokenIdsAfter[k];});
      });
    });
  }
});

import { computeMatchedSigmas, computeTailKlBuckets } from '../src/uni/opdRef';
import { buildUniOpdExplorerScene } from '../src/uni/scene/opdExplorerScene';

describe('B: NV 16916949 schedule and support', () => {
  it('inverts effective strength and excludes exact crossover duplicates', () => {
    const x=computeMatchedSigmas(.9);
    expect(x.sampleCount).toBe(34);
    expect(x.selected[0]).toBeCloseTo(.843410,6);
    expect(x.selected[1]).toBeCloseTo(.825,6);
    expect(x.sigmas[1]).toBeCloseTo(.887319,6);
    expect(computeMatchedSigmas(1).sampleCount).toBe(40);
    const k=Math.exp(.5), c=(1-k/(39+k))/.98;
    const exact=computeMatchedSigmas(1-(1-k/(k+1))/c,256,40);
    expect(exact.sampleCount).toBe(20);
    expect(()=>computeMatchedSigmas(.02)).toThrow();
  });
  it('retains small mass and handles zeros and saturated heads', () => {
    const t=Float32Array.from([.8,...Array(127).fill(1e-12),.2]);
    const s=Float32Array.from([.55,...Array(127).fill(.003),.069]);
    const kl=computeTailKlBuckets(t,s,128,128);
    expect(kl.forwardKl).toBeCloseTo(.512524753,7);
    expect(kl.reverseKl).toBeCloseTo(7.986279302,7);
    const a=Float32Array.of(1,0);
    const b=Float32Array.of(1-2**-22,2**-22);
    expect(computeTailKlBuckets(a,b,1,1).pStudentTailMass).toBe(2**-22);
    expect(computeTailKlBuckets(a,a).reverseKl).toBe(0);
    expect(computeTailKlBuckets(a,b).reverseKl).toBeGreaterThan(.0001);
  });
  it('draws both full series or rejects over-capacity', () => {
    expect(()=>buildUniOpdExplorerScene(null,{r:1,steps:2561})).toThrow();
    expect(buildUniOpdExplorerScene(null,{r:1,steps:2560}).opdReadOnly!.flowEditingOpd.matchedSigmas.sampleCount).toBe(2560);
  });
});


import { buildUniElasticD5Comparison } from '../src/uni/archReadouts';
import { cropUniKvCache, extractRowPastKvs } from '../src/uni/kvCache';

describe('C: measured KV layout and effective target', () => {
  for(const mode of ['legacy','ip2p'] as const) it(mode+' prunes by position and preserves logical indices', () => {
    const s=createUniSession(bundle);
    const a=s.startBranch({taskMode:'image_edit',guidanceMode:mode,prefillMode:'elastic_pruned'});
    const cache=a.prefixCache;
    const bytes=mode==='legacy'?104960:113152;
    expect(cache.wasteTelemetry.allocatedBytes).toBe(bytes);
    const d5=buildUniElasticD5Comparison('image_edit',14,cache);
    expect(d5.miniElasticPrunedPrefixKvBytes).toBe(bytes);
    expect(d5.elasticUDepth).toBe(18);
    expect(d5.elasticPrunedLayersExecuted).toBe(34);
    for(const slab of cache.slabs) {
      expect(slab.layers[17]?.k.length).toBe(48);
      for (const l of [18,33]) {
        const active=slab.routing.filter(x=>x===1).length;
        expect(slab.layers[l]?.k.length??0).toBe(active*16);
      }
    }
    expect(cropUniKvCache(cache,5).slabs[2]).toBe(cache.slabs[2]);
    expect(extractRowPastKvs(cache,0).pastKvs[33]).toBeNull();
    expect(extractRowPastKvs(cache,2).pastKvs[33]?.k.length).toBe(14*16);
    expect(buildUniElasticD5Comparison('image_edit',14,cache,[Float32Array.of(0),Float32Array.of(1)]).stage2UlpDiff).toBeGreaterThan(0);
  });
  it('honors U head requests and actual B=1', () => {
    const f=runUniForwardPass(bundle.core,{tokenIds:[1,10,6],maskMode:'causal',useCache:true,prefillMode:'elastic_pruned',downstreamTarget:'u',computeTextHead:true,computeGenHead:true});
    expect(f.textLogits).not.toBeNull();
    expect(f.newKvs[33]).not.toBeNull();
    const b=createUniSession(bundle).startBranch({taskMode:'text_to_image',guidanceScaleText:0,prefillMode:'elastic_pruned'});
    expect(buildUniElasticD5Comparison('text_to_image',6,b.prefixCache).miniElasticPrunedPrefixKvBytes).toBe(13824);
  });
});


import { buildUniTimelineDockState } from '../src/uni/app/timelineDock';
describe('D: admission and retained continuations', () => {
  it('rejects starts without eviction or id drift', () => {
    const s=createUniSession(bundle);
    for(let i=0;i<12;i++)s.startBranch({taskMode:'text_to_image'});
    const saved=s.getAllBranches();
    expect(()=>s.startBranch({taskMode:'text_to_image',promptTokenIds:[]})).toThrow();
    expect(s.getAllBranches().map(x=>x.branchId)).toEqual(saved.map(x=>x.branchId));
    expect(s.startBranch({taskMode:'text_to_image'}).branchId).toBe('branch-13');
    expect(()=>s.startBranch({taskMode:'object_grounding',groundingTags:Array(7).fill('cat')})).toThrow();
  });
  it('enforces the measured byte limit independently of counts', () => {
    const s=createUniSession(bundle);
    for(let i=0;i<12;i++){
      s.startBranch({taskMode:'image_edit',promptTokenIds:Array(48).fill(1)});
      expect(s.auditMemory().withinBudget).toBe(true);
    }
    expect(s.getAllBranches().length).toBeLessThan(12);
  });
  it('reads do not redirect a detached fork or invent a terminal child', () => {
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_to_image'});
    const a=s.stepBranch()!;
    const child=s.forkBranch(a.recordId);
    s.getSnapshot();s.getActiveInspection();s.auditMemory();
    expect(s.getActiveBranchId()).toBe(child.branchId);
    expect(s.stepBranch()!.branchId).toBe(child.branchId);
    s.runBranchToCompletion();
    expect(()=>s.forkBranch(s.getActiveRecordId()!)).toThrow();
  });
  for(const maxNewTokens of [4,8,16])it('derives finish at '+maxNewTokens,()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_understanding',maxNewTokens});
    for(let i=0;i<32;i++){
      const can=buildUniTimelineDockState(s).canExecuteStep;
      const rec=s.stepBranch();
      expect(can).toBe(!!rec);
      if (!rec) return;
    }
    throw Error('never terminated');
  });
});


describe('D: retention boundaries', () => {
  for(const taskMode of ['text_understanding','object_grounding'] as const) {
    for (const causalContext of [true,false]) {
      it('resumes '+taskMode+' after prefill eviction, preseed='+causalContext,()=>{
        const exercise=(evict:boolean)=>{
          const s=createUniSession(bundle);
          // Compress the same FIFO boundary to three records: rec-1 falls
          // outside retention exactly as rec-2 becomes the oldest survivor.
          if(evict)Object.defineProperty(s,'maxRecords',{value:3,enumerable:true,writable:true});
          s.startBranch({taskMode,causalContext,groundingSteps:4});
          const checkpoint=s.stepBranch()!;
          s.startBranch({taskMode:'text_to_image',guidanceScaleText:0});
          s.stepBranch();
          if(evict) {
            expect(s.getRecord('rec-1')).toBeUndefined();
            expect(s.getRecord('rec-2')?.ancestryTruncated).toBe(true);
            expect(buildUniTimelineDockState(s).canExecuteStep).toBe(true);
          }
          const fork=s.forkBranch(checkpoint.recordId,{seed:7});
          const output=s.runBranchToCompletion(fork.branchId,3);
          expect(output).toHaveLength(3);
          expect(s.getAllBranches().every(b=>b.recordIds.length>0)).toBe(true);
          expect(s.auditMemory().withinBudget).toBe(true);
          return output.map(rec=>rec.textState!.tokenIds);
        };
        expect(exercise(true)).toEqual(exercise(false));
      });
    }
  }
  it('failed step conserves the cursor, PRNG and record counter',()=>{
    const s=createUniSession(bundle);
    const ref=createUniSession(bundle);
    for(const x of [s,ref])x.startBranch({taskMode:'text_to_image',seed:12});
    const max=s.maxAllowedBytes;
    Object.defineProperty(s,'maxAllowedBytes',{value:1,enumerable:true,writable:true});
    expect(()=>s.stepBranch()).toThrow();
    Object.defineProperty(s,'maxAllowedBytes',{value:max});
    expect(s.getActiveRecordId()).toBe('rec-1');
    expect(s.stepBranch()!.imageState).toEqual(ref.stepBranch()!.imageState);
    expect(s.getActiveRecordId()).toBe('rec-2');
  });
});

describe('E: matched replay and session/UI truth', () => {
  it('replays the selected cursor, never the first task match, at zero, middle and terminal',()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'image_edit',seed:9,promptTokenIds:[1,2]});
    s.startBranch({taskMode:'image_edit',seed:9,promptTokenIds:[1,3],activationSteps:4,refinementSteps:1});
    s.runBranchToCompletion();
    const b=s.getBranch(s.getActiveBranchId()!)!;
    for (const index of [0,2,4]) {
      const original=s.getRecord(b.recordIds[index])!;
      s.setActiveRecord(original.recordId);
      const before=s.getActiveInspection()!.guidedGenLogits;
      const c=s.compareGeneration({prefillMode:'elastic_pruned'});
      expect(c.recordIds.length).toBe(index+1);
      expect(s.getActiveInspection()!.guidedGenLogits).toEqual(before);
      expect(s.compareGeneration({guidanceMode:'ip2p'}).prefixCache.slabs[2].routing[1]).toBe(1);
      s.compareGeneration({guidanceMode:'legacy',prefillMode:'hf_faithful'});
      expect(s.getActiveInspection()!.guidedGenLogits).toEqual(before);
      expect(s.isBranchFinished(s.getActiveBranchId()!)).toBe(index===4);
    }
  });
  it('keeps custom pixels independent and locked cells separate from geometric padding',()=>{
    const s=createUniSession(bundle);
    const sourceImage={...edit.sourceImage,width:8,height:16};
    const b=s.startBranch({taskMode:'image_edit',sourceImage,lockSourcePaddingVq:false});
    const image=s.getSourceImage(b.branchId);
    expect(image.width).toBe(8);
    image.data[0]+=1;
    expect(s.getSourceImage(b.branchId).data[0]).toBe(sourceImage.data[0]);
    expect(b.sourcePaddingMask!.lockedCellCount).toBe(0);
    const dock=buildUniTimelineDockState(s,{readOnly:true});
    expect(dock.canExecuteStep || dock.canFork || dock.tourActive).toBe(false);
    expect(dock.readOnly).toBe(true);
  });
});

import { runVisualInputPipelines } from '../src/uni/scene/visualInputScene';
it('E4: an explicit matching preset does not override branch pixels or lock truth', () => {
  const s=createUniSession(bundle);
  const sourceImage={...edit.sourceImage,width:8,height:16};
  const b=s.startBranch({taskMode:'image_edit',sourceImage,lockSourcePaddingVq:false});
  const {run}=runVisualInputPipelines(s,{scenePresetId:b.scenePresetId});
  expect(run.sourceImage.width).toBe(8);
  expect(run.paddingLockMask.lockedCellCount).toBe(0);
});
import { vi } from 'vitest';
import { pickHitToUniCell, resolveUniSessionContext, UniFlatFlowBufferBuilder } from '../src/uni/scene/provenance';
import { buildUniJointAttnScene } from '../src/uni/scene/jointAttnCutaway';
import { packUniJointAttnAtlas, readAtlasTexel } from '../src/uni/scene/jointAttnAtlas';
import { buildUniOutputEditScene } from '../src/uni/scene/outputEditScene';
import { buildUniRefinementCanvasScene } from '../src/uni/scene/refinementCanvasScene';

describe('F: joint cells and output provenance', () => {
  it('scores and softmax match overview visibility at every window cell and head',()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'image_edit',prefillMode:'elastic_pruned'});
    const ctx=resolveUniSessionContext(s);
    for(const l of [17,18,33]) {
      const trace=ctx.resolveLayerTrace(l,2), a=trace.attention;
      for(let h=0;h<8;h++){
        const p=packUniJointAttnAtlas({trace,layerWeights:bundle.core.layers[l],selectedQHead:h});
        const score=p.regionMap.scores_selected, soft=p.regionMap.softmax_selected, overview=p.regionMap.softmax_overview;
        const masks:number[]=[], expected:number[]=[];
        for(let r=0;r<score.rows;r++)for(let c=0;c<score.cols;c++){
          const i=(p.qOffset+r)*a.kvLen+p.kOffset+c;
          const g=Number(!(a.effectiveMask[i] && Number.isFinite(a.scores[h*a.seqLen*a.kvLen+i])));
          for(const reg of [score,soft,overview]){
            masks.push(readAtlasTexel(p.atlas,reg.x0+c+(reg===overview?h*score.cols:0),reg.y0+r).g);
            expected.push(g);
          }
        }
        expect(masks).toEqual(expected);
      }
    }
  });
  it('decodes overview and rotary table cells, not the focus',()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_to_image'});
    s.stepBranch();
    const scene=buildUniJointAttnScene(s,{selectedQHead:2});
    const cell=(id:string,r:number,c:number)=>pickHitToUniCell({
      ...scene.pickBoxes.find(x=>x.tensorKey===id)!,hitRow:r,hitCol:c,t:1,point:[0,0,0],isFascia:false
    },'joint_attn')!;
    for(const h of [0,3,4,7])for(const c of [0,15]){
      expect(cell('softmax_overview',2,16*h+c)).toMatchObject({qHeadIndex:h,kvHeadIndex:h>>2,tokenIndex:2,absPosition:8,keyIndex:c});
    }
    expect(cell('w_q_u',1,1)).toMatchObject({tokenIndex:null,absPosition:null});
    for(const [row,col,plane] of [[3,3,3],[2,6,2],[1,8,null],[1,9,1],[4,9,null]] as const)
      expect(cell('rope_llama4_table',row,col)).toMatchObject({tokenIndex:null,absPosition:null,rotaryPlane:plane});
  });
  it('reports full prefix while the rail remains bounded',()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_to_image',promptTokenIds:Array(44).fill(1)});
    const scene=buildUniJointAttnScene(s,{layerIndex:18});
    expect(JSON.stringify(scene.calipers)).toContain('44');
    expect(scene.pickBoxes.find(x=>x.tensorKey==='d5_prefix_kv')!.gridCols).toBe(16);
  });
  it('links six child groups to six actual parent rows',()=>{
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_to_image'});s.stepBranch();
    const cubic=vi.spyOn(UniFlatFlowBufferBuilder.prototype,'addCubicXZ');
    try {
      const scene=buildUniRefinementCanvasScene(s);
      const f=scene.pickBoxes.find(x=>x.partId==='parent_tokens')!.frame!;
      for(let j=0;j<6;j++){
        const [p,,,q]=cubic.mock.calls[j];
        expect(q.z).toBeCloseTo(f.center[2]+((j+.5)/6-.5)*f.extent[2]);
        if(j>2)expect(p.z).not.toBe(cubic.mock.calls[j-3][0].z);
      }
    }finally{cubic.mockRestore();}
  });
  it('strips active guided rows, not raw branch logits; no B=3 story for T2I',()=>{
    for(const taskMode of ['image_edit','text_to_image'] as const)for(const guidanceScaleText of [0,3]){
      const s=createUniSession(bundle);
      s.startBranch({taskMode,guidanceMode:'ip2p',guidanceScaleText});s.stepBranch();
      const scene=buildUniOutputEditScene(s);
      const value=(id:string,r:number,c:number)=>{
        const reg=scene.atlasRegions.find(x=>x.id===id)!;
        return readAtlasTexel(scene.valueAtlas!,reg.x0+c,reg.y0+r).r;
      };
      for(let i=0;i<16;i++)for(let c=0;c<32;c++){
        expect(value('stripped_content_logits',i,c)).toBe(value('cfg_mixer_ip2p',Math.floor(i/4)*6+i%4,c));
      }
      if(taskMode==='text_to_image'){
        expect(JSON.stringify(scene.provenanceBadges)).not.toContain('Dual-CFG');
        expect(scene.pickBoxes.some(x=>x.semanticTag?.includes('cfg=2'))).toBe(false);
      }
    }
  });
  for(const n of [1,2,3,4,6])it('preserves '+n+' actual tags, partial slots and full positions',()=>{
    const s=createUniSession(bundle);
    const groundingTags=['sun','water','box','sun','cat','water'].slice(0,n);
    s.startBranch({taskMode:'object_grounding',groundingTags,groundingSteps:4});
    const pre=buildUniOutputEditScene(s).rgbPreviews[0]!;
    expect(pre.groundingBoxes).toEqual([]);
    expect(pre.caption).toContain('pending');
    s.stepBranch();
    const partial=buildUniOutputEditScene(s);
    expect(partial.atlasAudit!.hasOverlap).toBe(false);
    expect(partial.rgbPreviews[0].caption).toContain('pending');
    s.runBranchToCompletion();
    const boxes=buildUniOutputEditScene(s).rgbPreviews[0].groundingBoxes!;
    expect(boxes.map(b=>b.tag)).toEqual(groundingTags);
    const ids=s.getRecord(s.getActiveRecordId()!)!.textState!.tokenIds;
    boxes.forEach((box,i)=>expect([...box.locTokenIds]).toEqual([...ids.slice(i*9,i*9+4)]));
  });
});

import { groundingBounds } from '../src/uni/app/pixelCanvas';
it('F: keeps raw inverted coordinates and excludes invalid/degenerate rectangles from drawing',()=>{
  const raw=[4,9,1,6] as const;
  expect(groundingBounds(raw)).toMatchObject({drawable:true,bounds:[1,6,4,9],status:expect.stringContaining('inverted')});
  expect(raw).toEqual([4,9,1,6]);
  expect(groundingBounds([1,3,1,4]).drawable).toBe(false);
  expect(groundingBounds([NaN,0,1,4]).drawable).toBe(false);
});

it('F: rail spans actual visible solids; query and key rows include window origins',()=>{
  for (const n of [1,14,16,44]){
    const s=createUniSession(bundle);
    s.startBranch({taskMode:'text_to_image',promptTokenIds:Array(n).fill(1)});
    const scene=buildUniJointAttnScene(s,{layerIndex:18});
    const rail=scene.pickBoxes.find(x=>x.tensorKey==='d5_prefix_kv')!;
    expect(rail.gridCols).toBe(Math.min(n,16));
    expect(rail.max[0]-rail.min[0]).toBeCloseTo(5.4-.28*5.4/Math.min(n,16));
    if(n===44){
      const box=scene.pickBoxes.find(x=>x.tensorKey==='softmax_overview')!;
      const hit=pickHitToUniCell({...box,hitRow:3,hitCol:32*4+2,t:1,point:[0,0,0],isFascia:false},'joint_attn');
      expect(hit).toMatchObject({tokenIndex:15,absPosition:15,keyIndex:14,qHeadIndex:4,kvHeadIndex:1});
    }
  }
});
import { UNI_TOUR_BEATS } from '../src/uni/story/walkthrough';
import { searchUniLedger } from '../src/uni/spec';
import { analyzePrimeDepthFloorMismatch } from '../src/uni/tree';

describe('G: exact ledger and stage-order references',()=>{
  it('resolves every U/D chip uniquely across all 28 beats; keyword search includes the claim',()=>{
    for(const beat of UNI_TOUR_BEATS)for(const id of beat.ledgerRefs)
      expect(searchUniLedger(id).map(e=>e.id)).toEqual([id]);
    for(const id of ['D5','U1','U2','U3'])expect(searchUniLedger(' '+id.toLowerCase()+' ')).toHaveLength(1);
    expect(searchUniLedger('U99')).toHaveLength(0);
    expect(searchUniLedger('diffusion_tree').length).toBeGreaterThan(0);
    const first=searchUniLedger('U1')[0];
    expect(searchUniLedger(first.paperOrConfigClaim)).toContain(first);
  });
  it('compares stage-indexed rows for both U26 traversals',()=>{
    const rows=analyzePrimeDepthFloorMismatch(17,4).rows.filter(r=>r.stageIndex>0&&r.stageIndex<4);
    const equation=UNI_TOUR_BEATS[18].equation!;
    for(const k of ['trainLevel','inferLevel'] as const)
      expect(equation).toContain('['+rows.map(r=>r[k]).join(', ')+']');
  });
  it('pins verified references and removes invalid anchors',()=>{
    const text=JSON.stringify(searchUniLedger(''));
    expect(text).not.toMatch(/t2i\.tex:226|radio_h\.py:(1806|1634)|tokenizer_config\.json:164\b/);
    expect(text).toContain('17278');
  });
});
it('D-LRU: explicit successful selection refreshes recency without changing chronological history',()=>{
  const s=createUniSession(bundle);
  for(let i=0;i<12;i++)s.startBranch({taskMode:'text_to_image',guidanceScaleText:0});
  s.setActiveRecord('rec-1');
  expect(s.getAllRecords().map(r=>r.recordId)[0]).toBe('rec-1');
  s.startBranch({taskMode:'text_to_image',guidanceScaleText:0});
  expect(s.getRecord('rec-1')).toBeDefined();
  expect(s.getRecord('rec-2')).toBeUndefined();
});
it('G-count: mixed design distinguishes active paths from resident/exported tensors',()=>{
  const card=searchUniLedger('D1')[0]!;
  expect(card.verifiedGroundTruth).toContain('139,552');
  expect(card.verifiedGroundTruth).toContain('191,227');
  expect(card.verifiedGroundTruth).toContain('191,235');
  expect(card.verifiedGroundTruth).toContain('17.12B');
  expect(card.verifiedGroundTruth).toContain('18.27B');
});
it('E-lock: explicit diagnostic key covers a branch stream, retained records and prefix payload',()=>{
  const s=createUniSession(bundle);
  const branch=s.startBranch({taskMode:'text_to_image'});
  const before=s.continuationKey();
  const info=JSON.parse(before);
  expect(info.branches[0].stream).toHaveLength(4);
  expect(info.records).toEqual(['rec-1']);
  const k=branch.prefixCache.slabs[0].layers[0]!.k;
  k[0]=-k[0];
  expect(s.continuationKey()).not.toBe(before);
  k[0]=-k[0];
  s.auditMemory();
  expect(s.continuationKey()).toBe(before);
  s.stepBranch();
  expect(s.continuationKey()).not.toBe(before);
});

describe('Uni polish regressions (compareGeneration sibling reuse, detached fork, unstepped fork activation)', () => {
  it('reuses canonical comparison siblings across 14 alternating D5 toggles without evicting User VLM', () => {
    const sess = createUniSession();
    const vlm = sess.startBranch({ taskMode: 'visual_understanding', label: 'User VLM' });
    const t2i = sess.startBranch({ taskMode: 'text_to_image', prefillMode: 'hf_faithful' });
    sess.stepBranch(t2i.branchId);
    for (let i = 0; i < 14; i++) {
      sess.compareGeneration({ prefillMode: i % 2 === 0 ? 'elastic_pruned' : 'hf_faithful' });
    }
    expect(sess.getBranch(vlm.branchId)).toBeDefined();
    expect(sess.getBranch(t2i.branchId)).toBeDefined();
    expect(sess.getAllBranches().length).toBeLessThanOrEqual(3);
  });

  it('targets an active detached fork in compareGeneration and allows re-activating unstepped forks', () => {
    const sess = createUniSession();
    const edit = sess.startBranch({ taskMode: 'image_edit', guidanceMode: 'legacy', prefillMode: 'hf_faithful', seed: 117 });
    const r1 = sess.stepBranch(edit.branchId)!;
    const fork = sess.forkBranch(r1.recordId, { guidanceMode: 'ip2p', seed: 234 });
    expect(fork.recordIds).toHaveLength(0);
    const compared = sess.compareGeneration({ prefillMode: 'elastic_pruned' });
    expect(compared.guidanceMode).toBe('ip2p');
    expect(compared.prefillMode).toBe('elastic_pruned');
    const reactivated = sess.activateBranch(fork.branchId);
    expect(sess.getActiveBranchId()).toBe(fork.branchId);
    expect(reactivated.branchId).toBe(fork.branchId);
  });
});
