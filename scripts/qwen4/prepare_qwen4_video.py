"""Create the PEAR video policy from a verified official Qwen4 snapshot."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from trstack.pear_video import PearVideoExpert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('video_bundle', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base, bundle, output = args.base.resolve(), args.video_bundle.resolve(), args.output.resolve()
    index_name = 'model.safetensors.index.json'

    if not (base / 'MODEL-READY.json').is_file():
        raise FileNotFoundError('The official weight snapshot has not passed verification')
    config = json.loads((base / 'config.json').read_text())
    if config.get('model_type') != 'qwen4_moe':
        raise ValueError('Expected the official Qwen4 MoE snapshot')
    index = json.loads((base / index_name).read_text())
    names = set(index['weight_map'].values())
    if len(names) != 33 or not all((base / name).is_file() for name in names):
        raise FileNotFoundError('The Qwen4 snapshot index does not resolve all 33 shards')
    if output.exists():
        raise FileExistsError(output)
    if not bundle.is_dir():
        raise FileNotFoundError(bundle)

    torch.manual_seed(42)
    expert = PearVideoExpert(bundle, config['text_config']['hidden_size'], 'cpu')
    weights = {
        f'model.video_expert.{name}': value.detach().cpu().contiguous()
        for name, value in expert.state_dict().items()
    }
    if index['weight_map'].keys() & weights.keys():
        raise ValueError('Base model already contains expert weights')

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((base / '.modelscope-files.json').read_text())
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        draft = Path(temporary) / output.name
        draft.mkdir()
        for entry in manifest:
            name = Path(entry['Path'])
            if name.as_posix() in {'config.json', index_name}:
                continue
            link = draft / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(os.path.relpath(base / name, output / name.parent))
        expert_file = f'model-{len(names) + 1:05d}-of-{len(names) + 1:05d}.safetensors'
        save_file(weights, str(draft / expert_file), metadata={'format': 'pt'})
        index['weight_map'].update(dict.fromkeys(weights, expert_file))
        index['metadata']['total_size'] += sum(value.nbytes for value in weights.values())
        config['pear_video_expert'] = {'bundle': bundle.name, 'width': 256, 'n0_lora_rank': 8}
        (draft / index_name).write_text(json.dumps(index, indent=2) + '\n')
        (draft / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        draft.rename(output)

    if not all((output / name).is_file() for name in names | {expert_file}):
        raise RuntimeError('The derived checkpoint contains broken links')
    print(output)


if __name__ == '__main__':
    main()
