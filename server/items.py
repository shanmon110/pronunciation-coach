"""练习目标和题库。

句子由人工编写（初版，尚未经语音学专家审定）；大模型不参与出题。
每个目标对应申请书里的一项高优先级特征；"连读"是第二层，音段问题少了之后才成为优先目标。
"""
import random

# key → 显示名称、为什么要练（影响理解的理由）、层级（1 音段，2 连读）
FEATURES = {
    "n_l": {"name": "/n/ 和 /l/", "why": "混淆會讓人把 night 聽成 light。", "tier": 1},
    "r": {"name": "/r/", "why": "讀成 /l/ 或 /w/ 會讓人把 right 聽成 light。", "tier": 1},
    "v": {"name": "/v/", "why": "讀成 /w/ 或 /f/ 會讓人把 vest 聽成 west、van 聽成 fan。", "tier": 1},
    "z_s": {"name": "詞首的 /z/", "why": "讀成 /s/ 會讓人把 zoo 聽成 Sue。", "tier": 1},
    "cluster": {"name": "詞首輔音組合", "why": "漏掉一個音會讓人把 please 聽成 peas。", "tier": 1},
    "final_s": {"name": "詞尾 -s", "why": "漏掉會分不清單數複數（tasks / task）。", "tier": 1},
    "final_ed": {"name": "詞尾 -ed", "why": "漏掉會分不清過去和現在（walked / walk）。", "tier": 1},
    "ee_i": {"name": "長音 /iː/ 和短音 /ɪ/", "why": "混淆會讓人把 sheep 聽成 ship。", "tier": 1},
    "e_ae": {"name": "/ɛ/ 和 /æ/", "why": "混淆會讓人把 bed 聽成 bad。", "tier": 1},
    "diphthong": {"name": "雙元音", "why": "讀成單元音會讓 take、phone 變得難以辨認。", "tier": 1},
    "linking": {"name": "連讀", "why": "詞與詞之間不斷開，語流會更自然、更容易聽。這是建議，不是錯誤。", "tier": 2},
}

BANK = {
    "n_l": ["I need a new light at night.", "Nine people never left the line.", "No one knows the low number.",
            "Let Nancy know the lesson is late.", "The meal needs a little more lemon.", "Lunch at noon is not too long."],
    "r": ["The road on the right is really long.", "Read the rules before the race.", "Larry lost the red wallet.",
          "The rain ruined the long ride.", "Please correct the wrong reply.", "The library is around the corner."],
    "v": ["We visited a very wet village.", "Five of us have never moved.", "The view from the van was wonderful.",
          "Every visitor wants a seven day visa.", "Leave the vest in the west wing.", "Save the video for the weekend."],
    "z_s": ["The zoo has zebras and seals.", "Zip the bag and set it down.", "Zero is the same as nothing.",
            "The zone is safe after six.", "Zoe sent the zipper back."],
    "cluster": ["Please play the blue track.", "The plane flew across the clear sky.", "Bring the green plate from the fridge.",
                "Close the glass door slowly.", "The price of bread grew quickly.", "Try to speak clearly in class."],
    "final_s": ["She finishes her tasks before lunch.", "He asks a lot of questions.", "The shops close at six on weekdays.",
                "My boss likes short reports.", "It takes two weeks to get the results.", "The desks and chairs need new parts."],
    "final_ed": ["We walked home and watched a film.", "She finished the report and emailed it.", "They asked me and I agreed.",
                 "He missed the bus and called a taxi.", "I checked the list and booked the room.", "We talked about it and decided to wait."],
    "ee_i": ["Sit on this seat, please.", "These green beans are still cheap.", "Did he leave it in the bin?",
             "The ship will leave this week.", "Fill in the form and feel free to ask.", "Six sheep live on the hill."],
    "e_ae": ["My dad said the bed was bad.", "The man sent ten bags by taxi.", "Send the plan to the head of sales.",
             "Pack the pen and the map.", "Ten men sat at the back.", "I met Dan at the bank last September."],
    "diphthong": ["Take the phone and go home.", "They stayed late to make the cake.", "I hope the train is on time.",
                  "Don't close the main gate.", "Show me the way to the lake.", "My name is on the top page."],
    "linking": ["Pick it up and put it on.", "Turn off the light in an hour.", "I'll think about it and call again.",
                "Can I have a cup of tea?", "Look at it once in a while.", "Fill in all of it at once."],
}

# 起步诊断：12 句，合起来覆盖全部目标
ASSESS = [
    "I need a new light at night.", "The road on the right is really long.", "We visited a very wet village.",
    "The zoo has zebras and seals.", "Please play the blue track.", "She finishes her tasks before lunch.",
    "We walked home and watched a film.", "Sit on this seat, please.", "My dad said the bed was bad.",
    "Take the phone and go home.", "Pick it up and put it on.", "Can I have a cup of tea?",
]
ASSESS_MIN_OK = 8          # 至少这么多句分析成功，才给出诊断结果
MAX_PRIORITIES = 3
LINKING_MIN_RATE = 0.4     # 不连读的比例达到这个值，才把连读列为目标（未校准）


# ---------- 对立词：只差一个音、而且那个音属于练习目标的常见词对 ----------
# 用来在练习句里找"可靠的对立词"，好让界面同时给出两个词的示范（聽 sit / 聽 seat）。
# 这是一张通用的词表，不针对任何一条测试录音；句子里没有表中的词，就不显示两词示范。
# (目标, 词 A, A 的音, 词 B, B 的音)
CONTRAST_PAIRS = [
    ("ee_i", "ship", "ɪ", "sheep", "iː"), ("ee_i", "sit", "ɪ", "seat", "iː"), ("ee_i", "bit", "ɪ", "beat", "iː"),
    ("ee_i", "fill", "ɪ", "feel", "iː"), ("ee_i", "live", "ɪ", "leave", "iː"), ("ee_i", "hit", "ɪ", "heat", "iː"),
    ("ee_i", "chip", "ɪ", "cheap", "iː"), ("ee_i", "slip", "ɪ", "sleep", "iː"), ("ee_i", "bin", "ɪ", "bean", "iː"),
    ("n_l", "no", "n", "low", "l"), ("n_l", "night", "n", "light", "l"), ("n_l", "net", "n", "let", "l"),
    ("n_l", "nine", "n", "line", "l"), ("n_l", "need", "n", "lead", "l"), ("n_l", "knock", "n", "lock", "l"),
    ("n_l", "snow", "n", "slow", "l"),
    ("r", "right", "ɹ", "light", "l"), ("r", "road", "ɹ", "load", "l"), ("r", "read", "ɹ", "lead", "l"),
    ("r", "rock", "ɹ", "lock", "l"), ("r", "wrong", "ɹ", "long", "l"), ("r", "red", "ɹ", "led", "l"),
    ("v", "vest", "v", "west", "w"), ("v", "vine", "v", "wine", "w"), ("v", "vet", "v", "wet", "w"),
    ("v", "van", "v", "fan", "f"), ("v", "very", "v", "ferry", "f"),
    ("e_ae", "bed", "ɛ", "bad", "æ"), ("e_ae", "men", "ɛ", "man", "æ"), ("e_ae", "pen", "ɛ", "pan", "æ"),
    ("e_ae", "send", "ɛ", "sand", "æ"), ("e_ae", "said", "ɛ", "sad", "æ"),
    ("z_s", "zoo", "z", "Sue", "s"), ("z_s", "zip", "z", "sip", "s"),
]
_CONTRAST = {}
for _f, _a, _sa, _b, _sb in CONTRAST_PAIRS:
    _CONTRAST.setdefault(_a.lower(), []).append((_f, _b, _sa, _sb))
    _CONTRAST.setdefault(_b.lower(), []).append((_f, _a, _sb, _sa))


def contrast_for(words: list[str], prefer: str | None = None) -> dict | None:
    """在句子的词里找一个有对立词的词。同一对的两个词都出现在句子里时不算（示范分不清指哪个）。
    返回 {word, word_index, partner, sound, partner_sound, feature}；找不到返回 None。"""
    low = [w.lower() for w in words]
    found = []
    for i, w in enumerate(low):
        for f, partner, sound, psound in _CONTRAST.get(w, []):
            if partner.lower() not in low:
                found.append({"word": words[i], "word_index": i, "partner": partner, "sound": sound,
                              "partner_sound": psound, "feature": f})
    if not found:
        return None
    return next((c for c in found if c["feature"] == prefer), found[0])


# ---------- 短练习（試讀一句）：预设的一个词 + 一句自然的例句；next 是练完后"試試新詞"去的那一题 ----------
DRILLS = {
    "ship": {"sentence": "I saw a ship.", "word": "ship", "feature": "ee_i", "next": "sit"},
    "sheep": {"sentence": "I saw a sheep.", "word": "sheep", "feature": "ee_i", "next": "seat"},
    "sit": {"sentence": "Please sit here.", "word": "sit", "feature": "ee_i", "next": "ship"},
    "seat": {"sentence": "Take a seat.", "word": "seat", "feature": "ee_i", "next": "sheep"},
}
FIRST_DRILL = "ship"


def pick(feature: str, used: list[str]) -> str:
    pool = [s for s in BANK[feature] if s not in used] or BANK[feature]
    return random.choice(pool)


def summarise(counts: dict, words: dict) -> dict:
    """把起步诊断的统计变成：优先练 / 以后再练 / 目前稳定。
    counts: {feature: [机会次数, 出现问题次数]}；words: {feature: [出问题的词…]}
    """
    def entry(k):
        opp, err = counts.get(k, [0, 0])
        return {"feature": k, "name": FEATURES[k]["name"], "why": FEATURES[k]["why"],
                "opportunities": opp, "problems": err, "words": sorted(set(words.get(k, [])))[:5]}

    seg = [k for k, f in FEATURES.items() if f["tier"] == 1 and counts.get(k, [0, 0])[1] > 0]
    seg.sort(key=lambda k: (-counts[k][1], -counts[k][1] / max(counts[k][0], 1)))
    priorities, later = seg[:MAX_PRIORITIES], seg[MAX_PRIORITIES:]
    opp, err = counts.get("linking", [0, 0])
    if opp and err / opp >= LINKING_MIN_RATE:
        # 先音段、后连读：音段目标少于两个时，连读才进入优先目标
        (priorities if len(priorities) < 2 else later).append("linking")
    stable = [k for k in FEATURES if k not in priorities and k not in later and counts.get(k, [0, 0])[0] > 0]
    return {"priorities": [entry(k) for k in priorities], "later": [entry(k) for k in later],
            "stable": [entry(k) for k in stable]}
