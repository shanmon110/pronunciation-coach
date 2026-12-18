"""对一批已知答案的录音跑机器盲听，统计结果。

文件名约定：<答案>__<说话人>.wav，例如 no__Daniel.wav、light__speaker03.wav
用法：python tests/eval_clips.py runtime/data/tts_clips
"""
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from lessons import PAIRS  # noqa: E402
from listener import Listener, read_wav  # noqa: E402

PRON_HOME = Path(os.environ.get("PRON_HOME", str(Path(__file__).resolve().parent.parent / "runtime")))
KEY_TO_PAIR = {k: pid for pid, p in PAIRS.items() for k in p}


def main(clip_dir):
    listener = Listener(str(PRON_HOME / "models" / "wav2vec2-lv-60-espeak-cv-ft"))
    tally = Counter()
    for path in sorted(Path(clip_dir).glob("*.wav")):
        truth, speaker = path.stem.split("__", 1)
        r = listener.judge(read_wav(path.read_bytes()), KEY_TO_PAIR[truth])
        if r["status"] == "ok":
            outcome = "correct" if r["heard"] == truth else "WRONG"
        else:
            outcome = r["status"]
        tally[outcome] += 1
        print(f"{truth:6s} {speaker:22s} {outcome:10s} leaning={r.get('leaning')!s:6s} "
              f"margin={r.get('margin')!s:7s} per={r.get('phoneme_error_rate')!s:5s} {r.get('decoded', r.get('reason'))}")
    print("\n合计:", dict(tally))


if __name__ == "__main__":
    main(sys.argv[1])
