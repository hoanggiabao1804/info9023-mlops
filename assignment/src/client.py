"""Download pinned weights and exercise a local OpenAI-compatible HTTP API."""
import argparse
import asyncio
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
BASE_URL = os.environ.get('BASE_URL', 'http://localhost:8000/v1').rstrip('/')
MODEL_NAME = os.environ.get('SERVED_MODEL_NAME', 'lab7-qwen')
HEADERS = {'Authorization': 'Bearer ' + os.environ.get('API_KEY', 'lab7-local-key')}
TIMEOUT = httpx.Timeout(180.0, connect=10.0)


def payload(prompt, max_tokens=64, stream=False):
    return {'model': MODEL_NAME, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens, 'temperature': 0, 'stream': stream}


def save_report(name, data):
    destination = Path(os.environ.get('ARTIFACT_DIR', 'assignment/artifacts'))
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = destination / f'{name}-{stamp}.json'
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'Report: {path}', flush=True)


def chat(client, prompt, max_tokens=64):
    started = time.perf_counter()
    response = client.post(f'{BASE_URL}/chat/completions', json=payload(prompt, max_tokens))
    response.raise_for_status()
    result = response.json()
    content = result['choices'][0]['message']['content']
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Server returned empty assistant content')
    return {'content': content, 'usage': result['usage'],
            'finish_reason': result['choices'][0]['finish_reason'],
            'latency_seconds': time.perf_counter() - started}


def stream_chat(client, prompt, max_tokens=64, display=False):
    parts, done, finish_reason = [], False, None
    with client.stream('POST', f'{BASE_URL}/chat/completions',
                       json=payload(prompt, max_tokens, stream=True)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                done = True
                break
            chunk = json.loads(data)
            if 'error' in chunk:
                raise ValueError(str(chunk['error']))
            for choice in chunk.get('choices', []):
                text = choice.get('delta', {}).get('content') or ''
                parts.append(text)
                finish_reason = choice.get('finish_reason') or finish_reason
                if display:
                    print(text, end='', flush=True)
    content = ''.join(parts)
    if not done or not content.strip() or finish_reason is None:
        raise ValueError('Incomplete streaming response')
    if display:
        print()
    return {'content': content, 'finish_reason': finish_reason, 'received_done': done}


def verify():
    with httpx.Client(headers=HEADERS, timeout=TIMEOUT, trust_env=False) as client:
        health = client.get(BASE_URL.removesuffix('/v1') + '/health')
        health.raise_for_status()
        response = client.get(f'{BASE_URL}/models')
        response.raise_for_status()
        models = [model['id'] for model in response.json()['data']]
        if MODEL_NAME not in models:
            raise ValueError(f'Expected model {MODEL_NAME}, got {models}')
        normal = chat(client, 'What is Docker? Answer in one short sentence.')
        streaming = stream_chat(client, 'Name two benefits of using containers.')
        invalid = payload('Hello')
        invalid['model'] = 'missing-model-for-test'
        rejected = client.post(f'{BASE_URL}/chat/completions', json=invalid)
        if rejected.status_code != 404:
            raise ValueError(f'Invalid model should return 404, got {rejected.status_code}')
        unauthorized = client.get(f'{BASE_URL}/models', headers={'Authorization': 'Bearer wrong-key'})
        if unauthorized.status_code != 401:
            raise ValueError(f'Wrong API key should return 401, got {unauthorized.status_code}')
    report = {'status': 'passed', 'model': MODEL_NAME, 'base_url': BASE_URL,
              'model_revision': MODEL_REVISION, 'chat': normal, 'streaming': streaming,
              'invalid_model_status': rejected.status_code,
              'invalid_key_status': unauthorized.status_code}
    save_report('verification', report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


async def benchmark(requests, concurrency, max_tokens):
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(headers=HEADERS, timeout=TIMEOUT, trust_env=False) as client:
        async def one(index):
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        f'{BASE_URL}/chat/completions',
                        json=payload(f'Give one practical use of Docker. Example number {index}.', max_tokens))
                    response.raise_for_status()
                    value = response.json()
                    if not value['choices'][0]['message']['content']:
                        raise ValueError('Empty response')
                    return {'request': index, 'ok': True,
                            'latency_seconds': time.perf_counter() - started,
                            'completion_tokens': value['usage']['completion_tokens']}
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as error:
                    return {'request': index, 'ok': False, 'error': str(error)}
        start = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(requests)))
        elapsed = time.perf_counter() - start
    passed = [row for row in results if row['ok']]
    latencies = sorted(row['latency_seconds'] for row in passed)
    report = {'model': MODEL_NAME, 'requests': requests, 'concurrency': concurrency,
              'successful': len(passed), 'elapsed_seconds': elapsed,
              'requests_per_second': len(passed) / elapsed,
              'completion_tokens_per_second': sum(row['completion_tokens'] for row in passed) / elapsed,
              'latency_p50_seconds': latencies[math.ceil(len(latencies) * .5) - 1] if latencies else None,
              'latency_p95_seconds': latencies[math.ceil(len(latencies) * .95) - 1] if latencies else None,
              'results': results}
    save_report('benchmark', report)
    print(json.dumps(report, indent=2))
    if len(passed) != requests:
        raise RuntimeError('Some benchmark requests failed; see the report')


def download():
    from huggingface_hub import snapshot_download

    destination = Path(os.environ.get('MODEL_DIR', '/models/qwen'))
    metadata = {'repo_id': MODEL_ID, 'revision': MODEL_REVISION}
    marker = destination / 'lab7-model.json'
    if marker.exists() and json.loads(marker.read_text()) != metadata:
        raise ValueError('Destination contains a different model/revision')
    snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=destination,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model',
                                      '*.jinja', 'LICENSE*', 'README.md'], max_workers=2)
    if not (destination / 'config.json').is_file() or not list(destination.glob('*.safetensors')):
        raise ValueError('Incomplete model download')
    marker.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Model ready at {destination} (revision {MODEL_REVISION})')


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('verify')
    sub.add_parser('download')
    ask = sub.add_parser('chat')
    ask.add_argument('prompt', nargs='?', default='Explain MLOps in two short sentences.')
    ask.add_argument('--stream', action='store_true')
    ask.add_argument('--max-tokens', type=positive, default=128)
    bench = sub.add_parser('benchmark')
    bench.add_argument('--requests', type=positive, default=4)
    bench.add_argument('--concurrency', type=positive, default=2)
    bench.add_argument('--max-tokens', type=positive, default=64)
    args = parser.parse_args()
    if args.command == 'download':
        download()
    elif args.command == 'verify':
        verify()
    elif args.command == 'benchmark':
        asyncio.run(benchmark(args.requests, args.concurrency, args.max_tokens))
    else:
        with httpx.Client(headers=HEADERS, timeout=TIMEOUT, trust_env=False) as client:
            if args.stream:
                stream_chat(client, args.prompt, args.max_tokens, display=True)
            else:
                print(chat(client, args.prompt, args.max_tokens)['content'])


if __name__ == '__main__':
    main()
