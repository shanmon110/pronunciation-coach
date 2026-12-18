"""在 Mac 上生成逐音比对的测试录音：合成语音读"说出的句子"，再拿"目标句子"去比对。
用法：python3 tests/make_diag_clips.py <输出目录>
"""
import json, subprocess, sys
from pathlib import Path

CASES = [  # (说出的, 目标句, 预期类别；None 表示应无问题)
    ("How are you", "How are you", None),
    ("There's no risk", "There's no risk", None),
    ("Could you send the report by Friday", "Could you send the report by Friday", None),
    ("I walked into the office", "I walked into the office", None),
    ("There's low risk", "There's no risk", "n_l"),
    ("Switch to night mode", "Switch to light mode", "n_l"),
    ("That is the long way", "That is the wrong way", "r_l"),
    ("It is a west", "It is a vest", "v_w"),
    ("The ship is big", "The sheep is big", "ee_i"),
    ("It was a bad day", "It was a bed day", "e_ae"),
    ("Peas help me", "Please help me", "cluster"),
    ("I finished the task today", "I finished the tasks today", "final_s"),
    ("We walk into the room", "We walked into the room", "final_ed"),
    ("Sue is here", "Zoo is here", "z_s"),
    ("I think they are right", "I sink day are right", None),   # th → s / d：应视为口音，不纠正
]
VOICES = ["Daniel", "Samantha", "Karen"]
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
manifest = []
for n, (spoken, target, expect) in enumerate(CASES):
    for v in VOICES:
        name = f"c{n:02d}_{v}.wav"
        subprocess.run(["say", "-v", v, "-o", str(out / "tmp.aiff"), spoken], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(out / "tmp.aiff"), str(out / name)], check=True)
        manifest.append({"file": name, "spoken": spoken, "target": target, "expect": expect, "voice": v})
(out / "tmp.aiff").unlink()
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print(len(manifest), "clips")
