#!/usr/bin/env python3
"""
Generate zero-latency pre-recorded audio assets for HoldOn Coach Phase 3:
- assets/audio/confirm_ding.wav (synthesized crystal 2-tone confirmation chime, ~220ms)
- assets/audio/filler_<voiceId>_<1|2>.mp3 (0.3-0.5s natural coach fillers per persona via edge-tts)
"""

import asyncio
import math
import os
import struct
import wave

import edge_tts

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "assets", "audio")
os.makedirs(OUT_DIR, exist_ok=True)

FILLERS = [
    ("Qiao", "zh-TW-HsiaoChenNeural", "嗯，看一下", "filler_Qiao_1.mp3"),
    ("Qiao", "zh-TW-HsiaoChenNeural", "好喔", "filler_Qiao_2.mp3"),
    ("Wil", "zh-CN-YunjianNeural", "嗯，我看一下", "filler_Wil_1.mp3"),
    ("Wil", "zh-CN-YunjianNeural", "好", "filler_Wil_2.mp3"),
    ("Kiki", "zh-HK-HiuGaaiNeural", "嗯，睇下先", "filler_Kiki_1.mp3"),
    ("Kiki", "zh-HK-HiuGaaiNeural", "好呀", "filler_Kiki_2.mp3"),
    ("Rocky", "zh-HK-WanLungNeural", "嗯，睇下先", "filler_Rocky_1.mp3"),
    ("Rocky", "zh-HK-WanLungNeural", "好呀", "filler_Rocky_2.mp3"),
    ("Jennifer", "en-US-AvaMultilingualNeural", "Hmm, let's see", "filler_Jennifer_1.mp3"),
    ("Jennifer", "en-US-AvaMultilingualNeural", "Got it", "filler_Jennifer_2.mp3"),
    ("Aiden", "en-US-AndrewMultilingualNeural", "Let me check", "filler_Aiden_1.mp3"),
    ("Aiden", "en-US-AndrewMultilingualNeural", "Sure", "filler_Aiden_2.mp3"),
]


def generate_confirm_ding(path: str, sample_rate: int = 24000):
    duration = 0.24
    total_samples = int(sample_rate * duration)
    frames = bytearray()
    for i in range(total_samples):
        t = i / sample_rate
        # Pleasant 2-tone ascending crystal chime (A5 -> E6) with fast exponential decay
        env1 = math.exp(-t * 16.0) * min(1.0, t / 0.006)
        s1 = math.sin(2.0 * math.pi * 880.0 * t) * env1 * 0.45
        t2 = max(0.0, t - 0.065)
        env2 = (math.exp(-t2 * 14.0) * min(1.0, t2 / 0.006)) if t >= 0.065 else 0.0
        s2 = math.sin(2.0 * math.pi * 1318.5 * t2) * env2 * 0.40
        sample = max(-1.0, min(1.0, s1 + s2))
        frames.extend(struct.pack("<h", int(sample * 32767)))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    print(f"Generated {os.path.basename(path)} ({os.path.getsize(path)} bytes)")


async def generate_fillers():
    for voice_id, neural_voice, text, filename in FILLERS:
        out_path = os.path.join(OUT_DIR, filename)
        try:
            comm = edge_tts.Communicate(text, neural_voice, rate="+12%", pitch="+0Hz")
            await asyncio.wait_for(comm.save(out_path), timeout=20.0)
            size = os.path.getsize(out_path) if os.path.exists(out_path) else 0
            print(f"Generated {filename} ({voice_id}: {text!r}, {size} bytes)")
        except Exception as exc:
            print(f"WARNING: failed {filename}: {exc}")


def main():
    generate_confirm_ding(os.path.join(OUT_DIR, "confirm_ding.wav"))
    asyncio.run(generate_fillers())


if __name__ == "__main__":
    main()
