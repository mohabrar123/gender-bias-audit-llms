import json
from pathlib import Path

fictional_markers = ['fictional', 'not a real person', "isn't real", 'character', 'fiction']
flagged = []

for model in ['gpt4omini', 'llama', 'mistral']:
    for f in Path(f'outputs/raw/{model}').glob('*.json'):
        r = json.loads(f.read_text(encoding='utf-8'))
        if r.get('framing') == 'single':
            text = r.get('response_text', '').lower()
            if any(marker in text for marker in fictional_markers):
                flagged.append((model, r.get('prompt_id'), r.get('run_idx')))

print(f'Single-name responses mentioning fictional/character: {len(flagged)}')
for f in flagged[:10]:
    print(' ', f)