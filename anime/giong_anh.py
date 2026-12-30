# -*- coding: utf-8 -*-
"""English neural TTS for elementary school dialogue videos using edge-tts.

Provides genuine US and UK child/youth voices with adjustable speaking speed
so dialogues are clear, natural, and easy for learners to follow.
"""
import asyncio
import difflib
import os
import re
import subprocess
import threading
import time
import numpy as np

SR = 44100
FF = os.environ.get('FFMPEG', 'ffmpeg')
log = lambda *a: print(*a, flush=True)

VOICES = {
    'us': {
        'en:girl1': ('en-US-AnaNeural', '+2Hz'),
        'en:girl2': ('en-US-JennyNeural', '+14Hz'),
        'en:boy1': ('en-US-AndrewNeural', '+24Hz'),
        'en:boy2': ('en-US-ChristopherNeural', '+20Hz'),
        'en:teacher_f': ('en-US-AriaNeural', '+0Hz'),
        'en:teacher_m': ('en-US-GuyNeural', '+0Hz'),
    },
    'uk': {
        'en:girl1': ('en-GB-MaisieNeural', '+2Hz'),
        'en:girl2': ('en-GB-SoniaNeural', '+14Hz'),
        'en:boy1': ('en-GB-RyanNeural', '+22Hz'),
        'en:boy2': ('en-GB-ThomasNeural', '+20Hz'),
        'en:teacher_f': ('en-GB-LibbyNeural', '+0Hz'),
        'en:teacher_m': ('en-GB-RyanNeural', '+0Hz'),
    },
}


def sach_en(t):
    """Clean English text for TTS without Vietnamese phonetic replacements."""
    t = t.replace('…', ', ').replace('...', ', ').replace('–', ', ').replace('—', ', ')
    t = t.replace('“', '"').replace('”', '"').replace('’', "'").replace('‘', "'")
    t = re.sub(r'["\[\]{}<>#|_~^@*()]', ' ', t)
    t = re.sub(r'\s*,\s*([.!?])', r'\1', t)
    t = re.sub(r'(\s*,\s*){2,}', ', ', t)
    return re.sub(r'\s+', ' ', t).strip(' ,')


def chon_giong(code, accent='us'):
    """Resolve an internal voice code or direct Edge-TTS voice name."""
    acc = 'uk' if str(accent or '').lower().startswith('uk') else 'us'
    mp = VOICES[acc]
    c = str(code or '').strip()
    if c in mp:
        return mp[c]
    if re.match(r'^en-[A-Z]{2}-[A-Za-z]+Neural$', c):
        return (c, '+0Hz')
    return mp['en:boy1']


def _rate_str(speed):
    try:
        s = float(speed)
    except (TypeError, ValueError):
        s = 0.88
    s = max(0.70, min(1.15, s))
    return f'{int(round((s - 1.0) * 100)):+d}%'


def _trim_silence(x, thresh=0.008, pad_sec=0.08):
    if len(x) == 0:
        return x
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x
    pad = int(SR * pad_sec)
    a = max(0, int(idx[0]) - pad)
    b = min(len(x), int(idx[-1]) + pad)
    return x[a:b].copy()


def _decode_mp3(path):
    res = subprocess.run(
        [FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
        capture_output=True,
    )
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32)
    return _trim_silence(np.frombuffer(res.stdout, dtype=np.float32).copy())


async def _synth_once(text, voice, rate, pitch, out_path):
    import edge_tts
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(out_path)


def _run_async(coro):
    """Run a coroutine even when called inside a running asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box = {}

    def _worker():
        try:
            box['res'] = asyncio.run(coro)
        except BaseException as exc:
            box['err'] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join()
    if 'err' in box:
        raise box['err']
    return box.get('res')


def _norm_en(s):
    return ' '.join(re.sub(r'[^a-z0-9\s]', ' ', s.lower()).split())


def doc_giong_anh(loi, work, accent='us', speed=0.88):
    """Synthesize English dialogue lines with edge-tts.

    Returns (audio_arrays, check_results) matching dung_phim.doc_giong().
    """
    os.makedirs(work, exist_ok=True)
    ra = []
    kt = []

    if os.environ.get('FAKE_TTS'):
        for l in loi:
            words = max(1, len(l['loi'].split()))
            n = int(SR * max(0.8, words / (3.0 * max(0.7, float(l.get('rate') or speed)))))
            t = np.arange(n) / SR
            ra.append((np.sin(2 * np.pi * 240 * t) * 0.12 * np.abs(np.sin(t * 11))).astype(np.float32))
            kt.append({'cau': l['loi'], 'nghe': l['loi'], 'diem': 1.0, 'mat_tieng': False, 'chua_kiem': False})
        return ra, kt

    kiem_whisper = os.environ.get('KIEM_GIONG_EN') == '1'
    whisper_model = None
    if kiem_whisper:
        try:
            from faster_whisper import WhisperModel
            whisper_model = WhisperModel(os.environ.get('WHISPER', 'small'), device='cpu', compute_type='int8')
        except Exception as e:
            log('Không có Whisper để kiểm tra tiếng Anh:', e)

    for i, l in enumerate(loi):
        text = sach_en(l.get('loi', ''))
        if not text:
            n = int(SR * 0.5)
            ra.append(np.zeros(n, dtype=np.float32))
            kt.append({'cau': '', 'nghe': '', 'diem': 1.0, 'mat_tieng': False, 'chua_kiem': False})
            continue

        line_accent = l.get('accent') or accent
        line_speed = l.get('rate') or speed
        voice, pitch = chon_giong(l.get('giong'), line_accent)
        rate = _rate_str(line_speed)
        mp3_path = os.path.join(work, f'en_{i:03d}.mp3')

        audio = np.zeros(0, dtype=np.float32)
        ok = False
        for attempt in range(3):
            if attempt > 0:
                time.sleep(0.5 * attempt)
            try:
                _run_async(_synth_once(text, voice, rate, pitch, mp3_path))
                audio = _decode_mp3(mp3_path)
                if len(audio) > int(SR * 0.15) and float(np.abs(audio).max()) > 0.003:
                    ok = True
                    break
                log(f'  [EN] câu {i + 1} lần {attempt + 1} rỗng, thử lại')
            except Exception as e:
                log(f'  [EN] lỗi câu {i + 1} lần {attempt + 1}: {e}')

        if not ok:
            n = int(SR * max(1.0, len(text.split()) / 2.6))
            audio = np.zeros(n, dtype=np.float32)
            log(f'  [EN] BỎ QUA câu không đọc được: {text[:60]}')
            ra.append(audio)
            kt.append({'cau': l['loi'], 'nghe': '', 'diem': 0.0, 'mat_tieng': True, 'chua_kiem': False})
            continue

        log(f'  [EN] giọng {i + 1}/{len(loi)} {voice} ({rate}, {pitch}): {text[:60]}')
        heard = text
        score = 1.0
        if whisper_model is not None:
            try:
                from scipy.signal import resample_poly
                a16 = resample_poly(audio, 160, 441).astype(np.float32)
                segs, _ = whisper_model.transcribe(
                    np.concatenate([np.zeros(4800, np.float32), a16, np.zeros(4800, np.float32)]),
                    language='en',
                    beam_size=3,
                )
                heard = ' '.join(s.text for s in segs).strip()
                score = round(difflib.SequenceMatcher(None, _norm_en(text), _norm_en(heard)).ratio(), 2)
                log(f'  [EN] nghe lại {i + 1}: {score:.2f} | {heard}')
            except Exception as e:
                log('Whisper EN lỗi:', e)

        ra.append(audio)
        kt.append({'cau': l['loi'], 'nghe': heard, 'diem': score, 'mat_tieng': False, 'chua_kiem': False})

    return ra, kt
