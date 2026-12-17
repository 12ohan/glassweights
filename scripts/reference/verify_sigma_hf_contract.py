"""Offline gate. Supply a trusted HF hub cache with config.json for each
snapshot and the two reviewed source revisions (distill-3B-nfe2).
Run after export_sigma_params.mjs; no downloads or branch lookups.
"""
import argparse
import importlib
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from generate_sigma_pytorch_fixtures import load_tensor_bundle


def snapshot(root, entry):
    sha = entry['pinnedCommitSha']
    assert re.fullmatch('[a-f0-9]{40}', sha), entry
    return root / ('models--' + entry['repoId'].replace('/', '--')) / 'snapshots' / sha


def inventory(cache, entries, december):
    assert len(entries) == len({e['repoId'] for e in entries}) == 14
    assert len({e['pinnedCommitSha'] for e in entries}) == 14
    for e in entries:
        path = snapshot(cache, e)
        config = json.loads((path / 'config.json').read_text())
        match = re.search(r'-nfe(2|4|8|16)$', e['repoId'])
        if match:
            assert config['native_family'] == 'phased_dmd'
            assert config['native_nfe'] == int(match[1]) == e['nativeNfe']
        expected = [-3, 6] if december and match else None
        assert config.get('sampling_gamma_bounds') == e.get('samplingBounds') == expected, path
    return snapshot(cache, next(e for e in entries if e['repoId'].endswith('-3B-nfe2')))


def weights(tensors, depth):
    names = dict(embed_tokens='encoder.embed_tokens.weight', diffusion_head='diffusion_head.weight',
                 ar_head='ar_head.weight', final_norm='encoder.norm.weight',
                 e_raw='replaid_embedding_matrix.matrix', a_z='replaid_input_linear.weight',
                 a_c='replaid_selfcond_linear.weight', a_t='replaid_gamma_linear.weight',
                 bernstein_increments='noise_schedule.increment_values',
                 gamma_bounds='gamma_bounds.endpoint_values')
    for i in range(depth):
        base = f'layers.{i}.'
        for suffix in ('q', 'k', 'v', 'o', 'gate', 'up', 'down'):
            part = 'self_attn' if len(suffix) == 1 else 'mlp'
            names[base+'w_'+suffix] = f'encoder.{base}{part}.{suffix}_proj.weight'
        names[base+'norm1'] = f'encoder.{base}input_layernorm.weight'
        names[base+'norm2'] = f'encoder.{base}post_attention_layernorm.weight'
    return {k: tensors[n].float() for n, k in names.items()}


@torch.no_grad()
def verify(path, bundle, meta, case, new, data):
    pkg = 'sigma_' + path.name
    sys.modules[pkg] = ModuleType(pkg)
    sys.modules[pkg].__path__ = [str(path)]
    mod = importlib.import_module(pkg+'.modeling_nemotron_labs_sigma')
    cfg = json.loads((path/'config.json').read_text())
    for name in ('hidden_size', 'num_hidden_layers', 'head_dim', 'intermediate_size',
                 'num_attention_heads', 'num_key_value_heads', 'block_size', 'vocab_size'):
        key = re.sub('_([a-z])', lambda m: m[1].upper(), name)
        cfg[name] = meta['config'][key]
    cfg['torch_dtype'] = 'float32'
    model = mod.NemotronLabsSigmaModel(mod.NemotronLabsSigmaModel.config_class(**cfg)).float().eval()
    tensors, _ = load_tensor_bundle(bundle, meta)
    model.load_state_dict(weights(tensors, cfg['num_hidden_layers']), strict=True)
    prompt = torch.tensor([data['prompt']])
    with patch.object(model.encoder, 'forward', wraps=model.encoder.forward) as calls:
        ids, stats = model.generate_speculative(prompt, max_new_tokens=3, return_stats=True,
                                               generator=torch.Generator().manual_seed(777))
        assert ids[0, -3:].tolist() == case['greedy']
        assert calls.call_count == 1 + (2 if new else 3) * stats['rounds']
    pos = torch.tensor([16383, 16384])
    h = model.encoder(model.encoder.embed_tokens(torch.tensor([[0, 1]])), pos[None],
                      pos, None, None, None)
    torch.testing.assert_close(h.flatten(), torch.tensor(case['long']), atol=5e-5, rtol=5e-5)
    if new:
        try:
            model.generate(prompt, steps=3, max_new_tokens=8)
        except ValueError as exc:
            assert 'NFE' in str(exc)
        else:
            raise AssertionError('off-grid NFE accepted')
        noise = [torch.tensor(row, dtype=torch.float64).view(1, 8, 16) for row in data['noise']]
        with patch.object(model, '_denoise_block', wraps=model._denoise_block) as reads, \
                patch.object(torch, 'randn', side_effect=noise):
            generated, _ = model.generate(prompt, max_new_tokens=8)
            assert [call.args[1].item() for call in reads.call_args_list] == [6, 1.5, -3]
            assert generated[0, -8:].tolist() == case['dmd']
    print(meta['configId'], path.name, stats, 'OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--params-dir', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.params_dir/'sigma_hf_contract.json').read_text())
    meta = json.loads((args.params_dir/'sigma_manifest.json').read_text())
    torch.set_num_threads(1)
    for version in ('november', 'december'):
        new = version == 'december'
        path = inventory(args.cache, data[version], new)
        for scale in ('c1', 'c2'):
            verify(path, args.params_dir, meta[scale], data[scale], new, data)


if __name__ == '__main__':
    main()
