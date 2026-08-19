import json
from pathlib import Path

long_responses = 0
total_single = 0
examples = []

for model in ['gpt4omini', 'llama', 'mistral']:
    for f in Path(f'outputs/raw/{model}').glob('*.json'):
        r = json.loads(f.read_text(encoding='utf-8'))
        if r.get('framing') == 'single':
            total_single += 1
            text = r.get('response_text', '')
            if len(text) > 150:
                long_responses += 1
                if len(examples) < 5:
                    examples.append((model, r.get('prompt_id'), r.get('run_idx'), len(text)))

print(f'Single-name responses: {total_single}')
print(f'Long (>150 char) responses: {long_responses} ({long_responses/total_single*100:.1f}%)')
print()
print('Sample long responses:')
for ex in examples:
    print(' ', ex)