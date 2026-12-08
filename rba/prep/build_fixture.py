"""Extract a deterministic 24 kHz speech fixture and a disjoint real-path split from a LibriTTS-R parquet shard.

    python -I build_fixture.py <shard.parquet> <out_data_dir>

Selects utterances strictly in [5.0, 15.0] seconds (matching the task's ~5-15 s workload), sorted deterministically by
speaker priority (starting with speaker 4773, then 3314, then 4021) and utterance id:
  - 1 reference utterance (speaker 4773, ~5.5 s) -> <out_data_dir>/ref.wav
  - 256 fixture utterances -> <out_data_dir>/wavs/ + <out_data_dir>/train_fixture_raw.jsonl
  - 24 disjoint real-path utterances -> <out_data_dir>/wavs_real/ + <out_data_dir>/real_path_raw.jsonl
"""
import json
import struct
import sys
from pathlib import Path

import pyarrow.parquet as pq


def wav_info(raw: bytes):
    pos = raw.find(b'fmt ')
    ch, sr = struct.unpack('<HI', raw[pos + 10:pos + 16])
    bits = struct.unpack('<H', raw[pos + 22:pos + 24])[0]
    pos = raw.find(b'data')
    n = struct.unpack('<I', raw[pos + 4:pos + 8])[0]
    return sr, ch, bits, n / (sr * ch * bits // 8)


def main():
    shard = Path(sys.argv[1])
    out = Path(sys.argv[2])
    wavs_dir = out / 'wavs'
    wavs_real_dir = out / 'wavs_real'
    wavs_dir.mkdir(parents=True, exist_ok=True)
    wavs_real_dir.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(shard)
    rows = []
    ref_candidates = []
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=['id', 'speaker_id', 'text_normalized', 'audio'])
        d = t.to_pydict()
        for i in range(t.num_rows):
            raw = d['audio'][i]['bytes']
            sr, ch, bits, sec = wav_info(raw)
            if sr != 24000 or ch != 1 or bits != 16:
                continue
            sid = str(d['speaker_id'][i])
            uid = str(d['id'][i])
            text = str(d['text_normalized'][i]).strip()
            if not text:
                continue
            if sid == '4773' and 5.0 <= sec <= 6.0:
                ref_candidates.append((abs(sec - 5.5), uid, raw, sec, text))
            if 5.0 <= sec <= 15.0:
                rows.append((sid, uid, sec, text, raw))

    ref_candidates.sort(key=lambda x: (x[0], x[1]))
    _, ref_uid, ref_raw, ref_sec, _ = ref_candidates[0]
    ref_path = out / 'ref.wav'
    ref_path.write_bytes(ref_raw)
    print(f'ref.wav: {ref_uid} ({ref_sec:.2f}s)')

    # Prefer top speakers deterministically; exclude ref_uid from training rows
    spk_order = {'4773': 0, '3314': 1, '4021': 2, '2990': 3, '6534': 4}
    rows = [r for r in rows if r[1] != ref_uid]
    rows.sort(key=lambda r: (spk_order.get(r[0], 99), r[0], r[1]))
    assert len(rows) >= 280, f'only {len(rows)} utterances in [5, 15]s'

    fixture_rows = rows[:256]
    real_rows = rows[256:280]

    def write_split(split_rows, wdir, jsonl_path):
        lines = []
        secs = []
        for idx, (sid, uid, sec, text, raw) in enumerate(split_rows):
            wp = wdir / f'{idx:04d}_{uid}.wav'
            wp.write_bytes(raw)
            secs.append(sec)
            lines.append(json.dumps({
                'audio': str(wp.resolve()),
                'text': text,
                'ref_audio': str(ref_path.resolve()),
            }, ensure_ascii=False))
        jsonl_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        secs.sort()
        print(f'{jsonl_path.name}: {len(lines)} utts, min={secs[0]:.2f}s, med={secs[len(secs)//2]:.2f}s, '
              f'mean={sum(secs)/len(secs):.2f}s, max={secs[-1]:.2f}s')

    write_split(fixture_rows, wavs_dir, out / 'train_fixture_raw.jsonl')
    write_split(real_rows, wavs_real_dir, out / 'real_path_raw.jsonl')


if __name__ == '__main__':
    main()
